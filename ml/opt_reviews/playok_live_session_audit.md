# PlayOK Live Session, Bridge & Spectator Collector Audit (Phase 6)

> **Scope & Safety:** Strictly read-only audit of live Mac Mini ARM64 v11 telemetry (`ml/data/live_hands.jsonl`, `ml/data/live_evals.jsonl`), `extension/playok_bridge.js`, and `playok_spectator_collector.mjs` (`/tmp/playok_spectator.log`, `ml/data/playok_spectated_hands.jsonl`). Zero edits made to `src/`, `extension/`, or running Mac Mini processes.

---

## Executive Summary

| Subsystem | Status | Key Verified Metrics |
|---|---|---|
| **Mac Mini Native Server (`native-crc32-*`)** | **Healthy (`0` errors)** | `101` hands (`L261–L361`, `3.85h`), `1,330/1,330` (100%) native decisions, `0` hand/decision errors, `0` `pass_dir_fallback`, `0` bridge/wasm fallbacks |
| **Live Elo & Match Record** | **Climbing (`+122` Mac Mini)** | Mac Mini: `1098 → 1220` (`+122`, peak `1235`; latest build `0e36311c`: `1153 → 1220`); `3/7` completed 1st (`42.9%`) + `3/3` leading 1st in opponent-abandoned matches (`go=-3`); All-time: `15/38` 1st (`39.5%`), `26/38` Top-2 (`68.4%`) |
| **ARM64 Latency (`0e36311c`, `n=858` evals)** | **PIMC fast; DD trick 6/7 starved** | Pass `p50=61ms / max=73ms`; PIMC `p50=24ms / max=54ms`; Moon `<1ms`; **Trick-6 non-forced DD hits `108ms` hard cap `42/50` (`84.0%`)**, **Trick-7 non-forced hits cap `26/58` (`44.8%`)**, Trick 8+ `0.0%` |
| **Moon-Choice Execution (`-26` vs `+26`)** | **100% Optimal (`14/14`)** | `14/14` moon choices (`11` pre-Mac-Mini + `3` Mac Mini) selected exact DP utility `argmax` (`2` `minus_26`, `12` `plus_26`) and `end_match_scores` confirm exact wire execution |
| **Bridge Auto-Join (`playok_bridge.js`)** | **Stable, but Elo-throttled** | `objective: "winner_take_all"` confirmed optimal for PlayOK Elo; **6 concrete Elo-climb & robustness improvements** identified for v12 rollout (bot is currently trapped vs `mean=1131` Elo tables with `900`-Elo anchors) |
| **Spectator Collector (`--workers 1`)** | **100% Healthy (`0` errors)** | `26/26` complete hands (`25` in current `50.3m` run), `dup=0`, `fail=0`, `bad_lines=0`; `mean_elo=1790.8` (`76.0%` seats `≥1700`, `46.2%` `≥1800`, `19.2%` `≥1900`, `max=2034`); projected **`~715 hands/24h`** (`~600–720/24h` realistic) |

---

## 1. Live Mac Mini v11 Telemetry Audit (`live_hands.jsonl` & `live_evals.jsonl`)

### 1.1 Session Segmentation & Health

`ml/data/live_hands.jsonl` (`361` records, `4,828` decisions) splits into three build eras:

| Era (`engine_build`) | Lines | Hands | Rating Span | Native Backend | Errors / `pass_dir_fallback` |
|---|---|---:|---|---|---|
| `pre-build-tag` | `L1–L260` | `260` | `1207 → 1374 → 1098` | `3,483/3,498` (`1` wasm on `L1`, `14` bridge on `L14`/`L260`) | `0` / `0` |
| `native-crc32-482f62ca` (Mac Mini v1) | `L261–L296` | `36` | `1098 → 1092 → 1153` | `474/474` (**100.0%**) | `0` / `0` |
| `native-crc32-0e36311c` (Mac Mini live) | `L297–L361` | `65` | `1153 → 1235 → 1220` | `856/856` (**100.0%**) | `0` / `0` |
| **Combined Mac Mini (`native-crc32-*`)** | **`L261–L361`** | **`101`** | **`1098 → 1220` (`+122`, peak `1235`)** | **`1,330/1,330` (100.0%)** | **`0` / `0`** |

- **Zero-error verification:** Across all `101` Mac Mini hands (`3.85h`, UTC `2026-12-04 04:30 → 08:21`) and all `860` server evals in `ml/data/live_evals.jsonl` (`858` tagged `native-crc32-0e36311c` + `2` startup untagged), there are **`0` hand errors, `0` decision errors, `0` `pass_dir_fallback` events, `0` wasm fallbacks, and `0` bridge `incomplete_history` fallbacks**.
- All `101` Mac Mini hands played pure standard Hearts (`jack_minus_10=false`), `0` unrated guests (`303/303` rated opponent seats), across rooms `#100...` (`82` hands) and `#200...` (`19` hands), `80` hands at `100pt` and `21` hands at `75pt`.

### 1.2 Match Record, Elo Trajectory & Empirical PlayOK Elo Mechanics

- **All-Time Completed Matches (`38` matches where `max(end_match_scores) >= target_score`):**
  - Placements: **`15` × 1st (`39.5%`)**, `11` × 2nd (`28.9%`), `4` × 3rd (`10.5%`), `8` × 4th (`21.1%`) → **`68.4%` Top-2** (random baseline: `25%` 1st / `50%` Top-2).
  - **Empirical PlayOK Elo Formula Confirmation:** Measuring next-hand rating delta by placement across all 38 matches proves PlayOK Hearts is strictly **winner-take-all**:
    - **1st (`n=15`)**: `mean = +41.7 Elo` (`min=+22`, `max=+61`; e.g., `L84` vs `1293` avg gave `+60`, `L30` vs `1332` avg gave `+59`).
    - **2nd (`n=11`)**: `mean = -19.8 Elo` (`min=-58`, `max=-7` — **11/11 2nd-place finishes lost Elo**).
    - **3rd (`n=4`)**: `mean = -40.2 Elo` (`min=-66`, `max=-18`).
    - **4th (`n=8`)**: `mean = -17.0 Elo` (`min=-22`, `max=-12`).
    - *Takeaway:* `objective: "winner_take_all"` in `playok_bridge.js` (`L2682`) is **100% aligned** with PlayOK's actual rating formula.
- **Mac Mini `native-crc32-*` Match Log (`7` completed + `3` opponent-abandoned `go=-3`):**
  - Rating trajectory: `1098 → 1086 → 1107 → 1092 → 1153 → 1199 → 1181 → 1198 → 1200 → 1235 (peak) → 1220`.
  - Completed matches (`n=7`): **`3` × 1st (`42.9%`)**, `4` × 4th (`L267`, `L288`, `L312`, `L352`).
  - Abandoned matches (`go=-3`, `n=3`): bot led **1st place in `3/3`** (`L279`: `[26,58,81,69]` `+21` Elo; `L326`: `[69,95,86,88]` `+17` Elo; `L361`: `[29,36,68,75]` latest).
  - **Opponent Elo bottleneck:** Across all `303` Mac Mini opponent seats, `mean=1130.8`, `p50=1160.0`, `min=726`, **`max=1297`** — the bot **never once faced a 1300+ opponent** despite sitting in `#100...` alongside `1700–2034` Elo tables. Worse, `L352` (`4th`, `-15` Elo) and `L361` were both played at Table `#202` against a `901–905` rated anchor.

### 1.3 Mac Mini ARM64 Latency Distribution & Trick-6/7 `108ms` DD Collapse

Server-side timings from `ml/data/live_evals.jsonl` (`native-crc32-0e36311c`, `n=858`) vs end-to-end client RTT in `ml/data/live_hands.jsonl`:

| Mode | `n` | Server `p50` | Server `mean` | Server `p90` | Server `p95` | Server `p99` | Server `max` | Client RTT `p50 / p95 / max` |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **Pass** | `51` | `61.0ms` | `56.1ms` | `68.0ms` | `70.5ms` | `72.5ms` | `73.0ms` | `64.0 / 85.0 / 97.0ms` |
| **Play PIMC (`t0–t5`)** | `382` | `24.0ms` | `21.4ms` | `41.0ms` | `45.0ms` | `50.2ms` | `54.0ms` | `27.0 / 47.0 / 57.0ms` |
| **Play DD (`t6–t12`)** | `423` | `0.0ms` | `24.0ms` | `108.0ms` | `108.0ms` | `108.0ms` | `108.0ms` | `3.0 / 110.0 / 113.0ms` |
| **Moon Choice** | `2` | `0.0ms` | `0.0ms` | `0.0ms` | `0.0ms` | `0.0ms` | `0.0ms` | `1.0 / 2.0 / 2.0ms` |

*(Note: Upgrading from `482f62ca` to `0e36311c` also eliminated the `350–440ms` pass latency tail — dropping max pass latency from `440ms` to `73ms` server / `97ms` client.)*

**LIVE CONFIRMATION OF TRICK-6 & TRICK-7 `108ms` DD DEADLINE COLLAPSE ON MAC MINI ARM64:**

| Trick | All Plays (`≥105ms` cap hit) | **Non-Forced (`legal_moves > 1`) Cap Hit** | Non-Forced Server `p50 / p95 / max` | Mac Mini All `native-crc32-*` Non-Forced Cap Hit |
|---|---:|---:|---|---:|
| **Trick 6 (`t=6`)** | `42 / 63` (`66.7%`) | **`42 / 50` (`84.0%`)** | **`108.0 / 108.0 / 108.0ms`** | **`70 / 83` (`84.3%`)** |
| **Trick 7 (`t=7`)** | `26 / 63` (`41.3%`) | **`26 / 58` (`44.8%`)** | **`96.0 / 108.0 / 108.0ms`** | **`39 / 90` (`43.3%`)** |
| **Trick 8 (`t=8`)** | `0 / 63` (`0.0%`) | **`0 / 57` (`0.0%`)** | `15.0 / 61.4 / 87.0ms` | **`0 / 88` (`0.0%`)** |
| **Trick 9 (`t=9`)** | `0 / 63` (`0.0%`) | `0 / 59` (`0.0%`) | `1.0 / 9.0 / 18.0ms` | `0 / 87` (`0.0%`) |
| **Tricks 10–12** | `0 / 171` (`0.0%`) | `0 / 105` (`0.0%`) | `0.0 / 1.0 / 6.0ms` | `0 / 165` (`0.0%`) |

> **Diagnosis:** Even on Apple Silicon ARM64, **84.0% of non-forced Trick-6 plays** and **44.8% of non-forced Trick-7 plays** slam straight into the `108ms` DD wall and abort mid-search with starved world counts, whereas Trick 8 finishes in `p50=15ms / max=87ms` with **0.0% deadline truncation**. This live telemetry directly validates Phase 4's finding: raising `endgame_dd_min_trick` from `6 → 8` (or giving Trick 7 a higher time budget / hybrid PIMC) in v12 will eliminate all live DD starvation with zero UX slowdown (`PIMC t5` takes only `17ms` median!).

### 1.4 Moon-Choice (`-26` vs `+26`) Audit

All **14 / 14 (`100.0%`)** moon-choice events in `ml/data/live_hands.jsonl` (`L15, L19, L25, L54, L93, L99, L108, L175, L181, L210, L221` pre-Mac-Mini; `L295, L313, L354` on Mac Mini `native-crc32-*`) were audited against native DP utilities and resulting `end_match_scores`:
- **14/14** selected exact `argmax(minus_26_utility[0], plus_26_utility[0])` (`minus_26` on `L15` `[51,24,38,17]→[25,24,38,17]` `22.94 vs 16.16` and `L175` `[62,25,60,61]→[36,25,60,61]` `19.51 vs 0.00`; `plus_26` on the other 12 including instant `100.0%` match wins on `L19` & `L93`).
- `executeMoonChoice` (`extension/playok_bridge.js:2794–2803`) sent the exact matching wire packet `[92, tableId, 8, 1, choice, elapsedTenths]` (`-1` vs `+1`) on 14/14 events in `1–2ms` on Mac Mini.

---

## 2. `extension/playok_bridge.js` Read-Only Audit (Elo-Climb & Robustness)

The bridge's core stability machinery (`syncTabLease`, `Watchdog 0`, `recoverToLobby`, `checkpointHand`/`recoverHand`, `executeMoonChoice`, and `objective: "winner_take_all"`) is clean and produced **0 errors / 0 fallbacks** across the Mac Mini run. However, inspecting table/room selection and hosting logic reveals **6 concrete Elo-climb & robustness issues** to address when upgrading the live bot to v12:

### 2.1 High-Impact Elo-Climb Bottlenecks

1. **Blind Post-Match Auto-Rematch at Low-Elo Tables (`autoJoinTick` Case 2c, `L2322–2330`)**
   - *Bug:* After a match finishes (`t.matchEndedAt > 0`), as soon as `canClickStart` flips true, Case 2c immediately sends `[85, t.tableId]` to rematch the **same table** without re-checking opponent ratings, guests, or target score.
   - *Live evidence:* In `L352 → L361`, `nickitak` (`1235` Elo) lost 4th at `#202` (`100pt`, opps `[905, 1266, 1172]`), dropped to `1220`, and immediately rematched the exact same `#202` table with the `901`-rated opponent.
   - *Fix for v12:* When `t.matchEndedAt > 0`, evaluate `computeTableLiveStats(lt)` before clicking Start. If `avgRating < rating - 100`, `minRating < rating - 250`, `guestCount > 0`, or a higher-EV table is open in the lobby, call `leaveTable(t.tableId, 45000)` instead of rematching.

2. **`filledCount * 1000` Swamps Opponent Elo & Permits All-Guest / Sub-1000 Tables (`scoreLobbyTableForMaxElo` `L1784–1810`, `isTableEligible` `L1767–1782`)**
   - *Bug:* `score += lt.filledCount * 1000` (`L1789`) guarantees that a `3/4` table of 3 guests (`3000 - 330 = 2670`) or three `900`-Elo players (`3000 + 420 - 250 = 3170`) outscores almost any `2/4` or `1/4` high-Elo table. Meanwhile `(live.avgRating - rating) * 1.1 + 220` (`L1794`) floors at `-250` (treating a `900`-avg table identically to a `1000`-avg table) and `isTableEligible` never blocks `all-guest` (`ratedCount === 0`) or extreme low-Elo anchor tables.
   - *Live evidence:* Mac Mini `nickitak` averaged `1130.8` opponent Elo (`max=1297`), never entering the `1400–1900` tables where PlayOK winner-take-all yields `+50..+61` Elo per win and minimal downside on loss.
   - *Fix for v12:*
     - Reduce seat-fill bonus from `1000` → `450–550` per filled seat.
     - Increase opponent Elo slope to `(avgRating - rating) * 2.5` clamped to `[-700, +1200]`, add `-250` penalty when `minRating < rating - 200`, and strongly penalize/skip `ratedCount === 0` (all-guest) tables whenever rated tables exist.

3. **Hosted Table Rating-Gate Qualification Bug & Missing Fast `7m` Time Control (`configureHostTableForMaxElo` `L1747–1765`)**
   - *Bug A:* Lines `1759–1761` gate hosted tables at `ttype = 3/4/5` (`1200+ / 1350+ / 1500+`) based on `roomQ.ratedCount >= 6/8` — which counts **all rated players of any Elo**, not players who actually qualify for `minRatingForTtype(targetTtype)`. Once `nickitak` crosses `1200/1350/1500` in a low-Elo room, it creates an unjoinable gated table and wastes `30s` waiting for `hostGateRelaxed` (`L2358`).
   - *Bug B:* `configureHostTableForMaxElo` sets `jr=0`, `gtype=1`, `nop=75`, `ttype`, **but omits the time-control option**, leaving hosted tables at PlayOK's slower default (`10m`) even though `scoreLobbyTableForMaxElo` (`L1804`) explicitly prefers `7m` (`+70`) for faster games/hr.
   - *Fix for v12:* Track per-threshold eligible player counts in `getCurrentRoomQuality()` (`eligibleCount(ttype) >= 5`) before gating, and set the `7m` time control on host creation (verify exact `op=82` key in `hr.js`).

4. **Blind `myFilled + 1` Table Hopping Ignores Table EV (`autoJoinTick` Case 2e, `L2345–2355`)**
   - *Bug:* While seated waiting (`myFilled < 4`), `findBestJoinableTable(allowJack, myFilled + 1, t.tableId)` hops to **any** table with one more player — even jumping out of a `2/4` `1600`-avg `75pt` table into a `3/4` `950`-avg `150pt` `15m` table!
   - *Fix for v12:* Only hop if `scoreLobbyTableForMaxElo(better, rating) > scoreLobbyTableForMaxElo(ltSelf, rating) + 250`.

### 2.2 Room Selection & Minor Robustness Improvements

5. **Room Selection Overweights Raw Headcount vs Elo & Drops Persisted Room Elo (`scoreRoomCandidate` `L1840–1856`, `getCurrentRoomQuality` `L485–515`)**
   - `score = room.count * 12` (`L1844`, uncapped) swamps `observedAvgElo` (capped at `180`, equal to just `15` bodies), so crowded low-Elo rooms permanently dominate leaner high-Elo rooms.
   - `getCurrentRoomQuality()` mutates `roomHistory` (`L506–512`) **without calling `saveRoomHistory()`**, so page recoveries wipe observed room Elo stats.
   - *Fix for v12:* Cap headcount saturation (e.g. `Math.min(room.count, 40) * 8`), weight `observedAvgElo` up to `+400`, and persist `saveRoomHistory()` periodically when room quality updates.

6. **Minor State Hygiene (`computeTableLiveStats` `L590` & `upsertLobbyTable` `L663`)**
   - `computeTableLiveStats` returns `avgRating: 1200` when `ratedCount === 0` (`L590`), conflating unrated/unknown tables with `1200`-Elo tables; callers should check `ratedCount > 0` explicitly (or default to `null`).
   - `t.isUnrated = entry.isUnrated || t.isUnrated;` (`L663`) latches `true` permanently even if a table host switches from unrated → rated before game start; use `entry.isUnrated` directly when lobby updates arrive pre-game.

---

## 3. Spectator Collector Health & 24-Hour Yield Projection

Audited `/tmp/playok_spectator.log` (`245` lines) and `ml/data/playok_spectated_hands.jsonl` (`26` hands):

- **Health Check:** **100% clean** — `0` errors, `0` crashes, `0` disconnects, `0` stalls, `dup=0`, `fail=0`, `bad_lines=0` across `3015s` (`50.3 min`) continuous runtime. Automatically rotates out of underfilled tables (`#134 → #110 → #134`) without dropping frames.
- **Data Completeness:** `26 / 26` (`100.0%`) complete 13-trick hands across `6` unique tables in `#100...` and `25` unique players; balanced pass directions (`left=11, right=5, across=4, hold=5`, all count-verified).
- **Elo Quality Distribution (`n=26` hands, `104` seat-hands):**
  - **Seat-level Elo:** `min=1583`, **`p50=1793`**, **`mean=1790.8`**, `p90=2014`, **`max=2034`**.
  - **Seat Elo Thresholds:**
    - `≥ 1600`: **`100 / 104` (`96.2%`)**
    - `≥ 1700`: **`79 / 104` (`76.0%`)**
    - `≥ 1800`: **`48 / 104` (`46.2%`)**
    - `≥ 1900`: **`20 / 104` (`19.2%`)**
    - `≥ 2000`: **`16 / 104` (`15.4%`)**
  - **Hand-average Elo:** `min=1621.5`, `p50=1826.2`, `mean=1790.8`, `max=1934.0` (`≥1700`: `73.1%`, `≥1800`: `61.5%`, `≥1900`: `15.4%`).
- **24-Hour Yield Projection (`--workers 1`):**
  - Observed steady-state capture rate: **`29.8 hands/hr`** (`25` hands in `50.25 min`).
  - **Linear 24h projection:** **`~715 hands/24h`** (`~21,500–23,000` non-forced high-Elo play decisions/day).
  - **Conservative 24h projection (accounting for off-peak lobby lull):** **`~580–680 hands/24h`** — still **more than doubling** our current `522`-hand human training corpus within 24 hours on a single zero-footprint worker.

---

## 4. Recommended Actions for v12 Live Deployment (Awaiting Approval)

1. **Engine v12 (`src/`):** Raise `endgame_dd_min_trick` from `6 → 8` (eliminating `84.0%` Trick-6 and `44.8%` Trick-7 `108ms` deadline collapse confirmed live on Mac Mini ARM64) alongside `hp_v2` / `pass_v12_v4_8desc`.
2. **Bridge v12 (`extension/playok_bridge.js`):** Apply Fixes #1–#4 above (post-match rematch Elo gate, steeper opponent-Elo scoring vs `filledCount`, eligible-player count for `ttype` host gating + `7m` time control, and EV-gated table hopping) so `nickitak` climbs out of `1130`-avg tables into `1400–1800+` high-EV tables.
3. **Human Corpus Refresh:** Keep `playok_spectator_collector.mjs --workers 1` running continuously; re-run `ml/refresh_human_dataset.py --upload-modal` after ~12–24h (`+350–700` new `~1790`-Elo hands) for `hp_v3` / v12.1 human-play fine-tuning.
