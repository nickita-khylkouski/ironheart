# Muse Ember — Deep Bug Hunt & Polish Audit — IronHeart

Reviewer: Muse Ember (review sub-agent, read-only; no source files modified, no Modal launched).
Date: 2026-12-03. Repo: `/Users/nickita/projects/t3-personal/outputs/ironheart`

## Method & verification baseline

- Read in full (or in the relevant ranges): `src/search/pimc.rs` (2162 lines),
  `src/search/endgame.rs` (3124), `src/search/sampler.rs` (2278), `src/search/neural_belief.rs` (1021),
  `src/bots/nnue.rs` (2607), `src/ml/obs.rs` (1149), `src/ml/ihbn.rs` (986), `src/bots/heuristic.rs` (4111),
  `src/core/{utility,rules,game,belief,card}.rs`, `ml/{obs,gpu_env,gpu_models}.py`,
  `extension/{playok_bridge,content,background,page_bridge}.js`, `src/api.rs` (reconnect path).
- Ran (read-only): `cargo test --lib --quiet` → **117 passed, 0 failed, 5 ignored** (29.5s);
  `node scripts/test_playok_bridge.mjs` → **8/8 PASS**.
- `ml/test_parity.py` / `ml/test_gpu_parity.py` could **not** be run in this environment
  (no `numpy`/`torch` in the local interpreter), so Python-side parity claims below are
  from line-by-line comparison, not execution. That itself is a polish gap: there is no CI
  gate here that runs the Python parity tests against the Rust encoder.
- Every bug below was verified in the actual code (quoted line numbers are from the current
  tree). Severity = impact × likelihood on the PlayOK75 (pairwise, target 75, moon −26/+26)
  path, which is the live path.

---

## BUG 1 — HIGH — PlayOK simulator always applies −26 moon, utility model assumes optimal −26/+26 branch

**Files:** `src/core/game.rs:554-562` (and `src/core/game.rs:297-300`, `src/arena_v5.rs:450`)

```rust
if allow_moon_minus_26 {
    if let Some(shooter) = outcome.moon_shooter {
        delta = [0i16; 4];
        delta[shooter] = -26;              // unconditional
    }
}
```

**Root cause / proof:** `outcome` comes from `final_hand_scores()` → `score_hand()` (classic:
shooter 0, others +26). `play_match_with_objective` then *always* converts a moon into
−26-for-shooter/0-others. It never calls `choose_moon_option()` (`src/core/utility.rs:423-440`),
which picks whichever branch maximises the shooter's *own* post-hand utility — the exact
branch `hand_outcome_utility_with_rules` (`utility.rs:447-466`) assumes everywhere in PIMC,
endgame, NNUE value expectation and `api.rs` moon-choice. Concrete divergence: scores
`[90,80,85,88]`, shooter 0 shoots a moon (test at `utility.rs:1386-1395`): the `+26` branch
is terminal 50.0 for the shooter, the `−26` branch is strictly worse. The utility stack
will value that moon as +26; every self-play/arena/training match that generated data
through `play_match_with_objective` (and `arena_v5.rs:450`, which uses classic `score_hand`
with no PlayOK branch at all) recorded −26. PIMC rollout values and the data they were
trained on therefore describe two different games. `total_hand_points` (game.rs:563) also
still adds `scored_points` (classic) while `scores` move by the −26 delta — the two
accounting streams disagree for the same hand.

**Fix (drop-in):**
```rust
if allow_moon_minus_26 {
    if let Some(shooter) = outcome.moon_shooter {
        delta = [0i16; 4];
        if choose_moon_option(scores, shooter, target_score, objective) == 1 {
            for p in 0..4 { if p != shooter { delta[p] = 26; } }
        } else {
            delta[shooter] = -26;
        }
    }
}
```
and thread the chosen branch into `total_hand_points`. Add a regression test: replay a
moon hand at `[90,80,85,88]` through `play_match_with_objective` and assert the shooter
gets +26 to opponents, matching `hand_outcome_utility_with_rules`.

---

## BUG 2 — HIGH — Endgame exact solver: mid-final-trick path uses the WTA/classic utility, ignoring objective & moon rule

**File:** `src/search/endgame.rs:1473` vs `:1436`

The trick-boundary last-trick O(1) path (1436) correctly calls
`hand_outcome_utility_with_rules(ctx.match_scores, final_pts, …, ctx.objective, ctx.allow_moon_minus_26)`.
The mid-trick twin (1473), reached when `trick_len > 0 && rem_cards == 4 - trick_len` and
every remaining seat holds exactly one card, calls:

```rust
hand_outcome_utility(ctx.match_scores, final_pts, ctx.target_score)  // WTA + classic moon
```

**Root cause / proof:** `hand_outcome_utility` (`utility.rs:347`) is hardcoded to
`MatchObjective::WinnerTakeAll`. On the PlayOK75 path this is wrong twice over: (a) the
pairwise table (payoffs in `[0,50]`, terminal when *anyone* ≥ target) is replaced by the
win-probability table (`[0,100]`, terminal only on unique-lowest); (b) a moon completed on
that last trick is scored classic `+26` instead of the shooter's optimal −26/+26 branch
(`utility.rs:447`). Any exact-DD value that flows through a mid-trick last-trick node —
i.e. essentially every 1-trick-left endgame under PlayOK — is therefore the value of a
different game, and it is stored into the TT as an exact entry, so the error propagates
to all ancestors. The existing oracle tests only use `MatchObjective::WinnerTakeAll`
(`endgame.rs` test `state()` helper, line ~2240, hardcodes WTA), which is why this is
invisible to the suite.

**Fix:** one-line: use `hand_outcome_utility_with_rules(…, ctx.objective, ctx.allow_moon_minus_26)`
at 1473, and add a PlayOK last-trick oracle test (compare against `oracle_search` with
`allow_moon_minus_26=true`).

---

## BUG 3 — HIGH — Heuristic PlayOK endgame bust-help / QS-flush is computed with the WTA table (`marginal_point_value` has no objective parameter)

**Files:** `src/core/utility.rs:472-495`, `src/bots/heuristic.rs:1393-1420`, `:1762-1780`

```rust
// utility.rs
let u_before = match_scores_utility(base, target_score)[my_seat];   // WinnerTakeAll, always
…
let u_after  = match_scores_utility(after, target_score)[my_seat];
```

`marginal_point_value` is the *only* marginal used by `endgame_pass_marginals`
(`heuristic.rs:1411-1413`, the pre-pass `(ramp, u_qs, u_h1)` triple) and by the
score-aware endgame pass archetype (`:1768-1777`); neither call site passes an objective,
and `PlayCtx` *does* carry `objective`/`allow_moon_minus_26` (`heuristic.rs:1016-1017`) —
it is simply not threaded here. Note the in-play analogue, `PlayCtx::marginal`
(`heuristic.rs:1155-1190`), correctly uses `smoothed_utility` → `match_scores_utility_for(…, self.objective)`,
so the heuristic is internally inconsistent: flush/bust decisions in play use pairwise
utility, the pass decisions that most need bust-help (pass Q♥/QS to a busting 4th place)
use WTA.

**Why it bites under PlayOK:** under WTA, feeding a 4th-place player who then reaches
75+ does *not* necessarily end the match (tied-lowest continues in sudden death), and the
payoff is 0/100; under PlayOK the match ends immediately and that player is paid a
pairwise rank score out of 50 while 1st/2nd/3rd are reshuffled. The sign and magnitude
of `marginal_point_value(seat, recip, 13, …)` differ between the two tables exactly in
the `max_score ≥ target−28` ramp region where `endgame_pass_marginals` activates
(`thresh = target−28`). Under WTA the smoothed cliff is also the wrong scale: endgame
pass scores are compared against heuristic constants tuned on 0..100, while the live
pairwise marginals live on 0..50.

**Fix:** add `objective: MatchObjective` (and, for the moon case, the rules wrapper) to
`marginal_point_value` → `marginal_point_value_for`, calling `match_scores_utility_for`
(and keep the old signature as a WTA wrapper for tests); thread `ctx.objective` through
`endgame_pass_marginals` at both call sites. Add a test asserting sign agreement between
`marginal_point_value_for(…, PlayOkPairwise)` and the smoothed `PlayCtx::marginal` on a
bust-help position.

---

## BUG 4 — HIGH (exactness) — Endgame symmetric-suit pruning collapses distinct solo suits; TT solo-count aliasing compounds it

**Files:** `src/search/endgame.rs:800-852` (`prune_symmetric_suits`), `:621-642,764-767` (`canonical_tt_hash`)

```rust
if hand_bits == all_bits {           // player holds the whole suit
    if seen_solo { pruned.0 &= !(0x1FFF << shift); } else { seen_solo = true; }
}
```

**Root cause / proof:** when the acting player is leading, or is void in the lead suit
(sloughing), *any* card from a suit they hold entirely is pruned down to a single suit —
regardless of that suit's size or identity. Counterexample: player is void in hearts,
holds all remaining clubs `{2♣,3♣}` (2 cards) and all remaining diamonds `{4♦}` (1 card).
Sloughing `4♦` makes them void in diamonds (they can next dump QS/hearts when diamonds
are led); sloughing `2♣` keeps the diamond and they must follow diamonds next time.
Those futures have different Max^n values, yet one move is deleted before search, so the
"exact" solver is not exact. The TT hash makes it worse: solo suits are merged into
`solo_cnt[owner]` (total cards, `endgame.rs:631`), so the two successors above
(clubs 1 + diamonds 1 vs clubs 2 + diamonds 0) both hash to `solo_cnt[player]=2` with
identical suit codes — the TT will return the first-evaluated value for both. C/D/S
symmetry is only sound when the suits are genuinely interchangeable; a size-2 vs size-1
solo pair is not (void timing differs), and merging by *count per owner* loses which
suit the owner is void in for the next lead.

**Fix:** delete rule 1 of `prune_symmetric_suits` (keep the identical-`compress_suit`
dedup, rule 2, which *is* sound since the owner sequence is identical), and in
`canonical_tt_hash` stop merging solo suits into `solo_cnt` — encode each non-lead
non-heart suit's `compress_suit` code normally (solo codes are just all-same-owner
sequences, already canonical). This costs some TT hit rate; it buys back exactness.

---

## BUG 5 — MEDIUM-HIGH — `build_determinized_state` leaves opponents' `passed`/`received`/`initial_hands` empty: the PIMC moon-pass tell is dead code in rollouts

**File:** `src/search/pimc.rs:479-545`

```rust
let mut passed = [EMPTY; 4]; let mut received = [EMPTY; 4];
passed[view.seat] = view.passed_out;  received[view.seat] = view.received;   // only me
if let Some(to) = view.passed_to { received[to] = view.passed_out; }
if let Some(from) = view.received_from { passed[from] = view.received; }
…
initial_hands[p] = hands[p].union(view.played_by[p]);   // current+played ≠ initial
```

**Proof of impact:** `opp_moon_alert` (`pimc.rs:494-497`) reads `st.received[p]` for
*opponents* `p` — in every determinized rollout state that is `EMPTY` (except the
recipient of *my* pass), so the "received a blatant 3-low-card moon pass" half of the
alert never fires in rollouts; opponents who were passed a moon hand are modelled with
the generic ensemble instead of `opp_bots[1]` (sharp moon defence), and neural opponent
rollouts are not suppressed for them. The same empty `passed`/`received` and the
reconstructed `initial_hands` (which omits cards passed out and double-counts cards
received, since `hands[p]` is post-pass) feed `HeuristicBot::choose_play_from_state`
→ `PlayCtx::from_state` (`heuristic.rs:1070-1085`), so every heuristic decision inside
a rollout sees `received_from`/`passed_out`/`initial_hand` that do not match the real
game for opponent seats — `detect_mode`'s low-pass-tell WatchMoon branch
(`heuristic.rs:2400-2402,2433-2446`) and the `received.suit_len ≥ 2` lead penalty
(`heuristic.rs:2872`) are silently disabled for 3 of 4 seats in all PIMC/pass rollouts.

**Fix:** carry the known pass triples through the world sampler (both samplers already
know `passed_to`/`received_from` for *my* pass in/out; the other two passes are not
known to me and cannot be invented — but at minimum (a) record them as *unknown*
rather than `EMPTY` where the consumer distinguishes, and (b) fix `initial_hands[p]` to
`hands[p] ∪ played_by[p] ∪ passed[p] \ received[p]` for seats whose passes are known,
which it currently isn't for anyone except the scalar fields above). The honest minimal
fix: make `opp_moon_alert`'s received-pass branch read the *view-level* tell
(`view.received_from`/`view.received`, already available in `evaluate_plays`) instead of
the determinized `st.received[p]`, and document that `initial_hands` in determinized
states is post-pass, not initial.

---

## BUG 6 — MEDIUM — The 2♣-leader lock in the neural belief sampler is unreachable; the MH sampler has no lock at all

**Files:** `src/search/neural_belief.rs:377-393`, `src/search/sampler.rs:238-310` (no 2♣ handling)

```rust
let opening_leader = if view.history_len > 0 { Some(view.history[0].leader as usize) }
    else if view.trick_len > 0 && view.trick_idx == 0 { Some(view.trick_leader) }
    else { None };                                   // trick_len == 0, trick_idx == 0 → None
```

At the opening lead — the only moment 2♣ is unseen and the lock matters — `history_len==0`
and `trick_len==0`, so `opening_leader` is `None` and 2♣ is pooled as a free card for
*any* opponent. If the view is for a non-leader seat at trick 0 (training-data generation,
`is_search`, advisor use), ~2/3 of sampled worlds put 2♣ in the wrong hand; the
determinized `HandState` kept `trick_leader` from the view, so `legal_moves` returns
`{2♣}` for a player who doesn't hold it (`src/core/rules.rs:60-62` only `debug_assert`s
containment) and `play_card` then "plays" a card from a hand that doesn't contain it —
duplicate card in `played` *and* in the real holder's hand, hand sizes drift by one.
In the PIMC root path this is masked because the acting seat at trick 0 *is* the leader
and holds 2♣ in `view.hand`, which is why the 100k-world test (`neural_belief.rs:961-1015`,
taken mid-hand) never catches it. The MH sampler (`prepare_sampler`) has the same hole
with no compensating lock.

**Fix:** `else if view.trick_idx == 0 { Some(view.trick_leader) }` (drop the `trick_len > 0`
conjunct — at trick 0 the leader is by definition the 2♣ holder, played or not; the
existing `played.contains(two_clubs)` guard already makes the post-play case a no-op),
and add the same lock to `prepare_sampler` before constraint propagation.

---

## BUG 7 — MEDIUM — Sampler hard-constraint violations are silently "repaired" instead of rejected

**File:** `src/search/sampler.rs:260-310, 660-700` (partial-pool & ultimate fallbacks)

Two places manufacture infeasible worlds rather than reporting inconsistency:

1. `prepare_sampler` (~line 295): a card in `rem_pool` with **zero** allowed opponents
   (e.g. all three opponents void in its suit, or a penalty-only opponent and a non-penalty
   card) is added to *every* opponent's allowed mask — the resulting world violates a
   hard void the sampler claims (doc comment, line ~255) to enforce at 100%.
2. The "ultimate unconstrained safety fallback" (~line 690) deals free cards to the
   first opponent with remaining need, ignoring `allowed` entirely, when backtracking fails.

`PreparedBelief` correctly returns `InconsistentObservation` for the same inputs
(`neural_belief.rs:410-426`), and PIMC falls back to the MH sampler on that error —
so the *worse* sampler is the fallback for the cases the better one rejects, which
includes every genuinely inconsistent extension/advisor state (see Bug 9). A world that
violates a void then produces `HandState` rollouts whose legal-move sets differ from
the real game.

**Fix:** return an empty world list (or `Err`) on `uncovered != 0` after the
unobserved-dead path, and delete the unconstrained fallback — PIMC already handles
`worlds.len() == 0` by falling through to heuristic evaluation in most paths; where it
doesn't, an explicit empty return is strictly better than a wrong world.

---

## BUG 8 — MEDIUM — Pass evaluation reports PlayOK scored points with the classic moon rule

**File:** `src/search/pimc.rs:1380,1394,1425` (`eval_pass_on_worlds`)

All three `(utility, scored_points)` returns use `score_hand(st.hand_points)` (classic:
shooter 0, others +26) while the utility half correctly uses
`hand_outcome_utility_with_rules(…, allow_moon_minus_26)`. When an *opponent* shoots the
moon under −26 rules, the seat we are evaluating is scored 26 in `avg_pts` although the
game scores them 0 (and vice versa for the shooter's own line). `pts_sum`/`avg_pts`
(`pimc.rs:1763-1778`) is only reported, not used for ranking, so this is a
reporting/training-label bug — but `avg pts/hand` is exactly the number a human reads
off the MC-Passer output to sanity-check a pass, and any downstream consumer of
`PassEval.reason` inherits the wrong figure.

**Fix:** derive scored points from the same branch the utility used:
`let (scored,_) = score_hand(…)` → if `allow_moon_minus_26` and moon, apply
`choose_moon_option` exactly as in Bug 1's fix (factor a tiny `scored_points_with_rules`
helper in `utility.rs` and use it in both places).

---

## BUG 9 — MEDIUM — Reconnect / mid-hand attach: Rust API defaults `trick_leader = 0`; bridge guesses the leader from the first observed card

**Files:** `src/api.rs:643-650`, `extension/playok_bridge.js:650-700` (`ingestTableTrickCards`)

- `api.rs`: with no completed tricks and no current trick, `trick_leader` stays `0`
  (relative seat 0 = me). After a mid-hand reconnect (`missing_tricks > 0`, `api.rs:716-723`)
  `trick_idx` is corrected but `trick_leader` is not — the determinized rollout then
  starts with the wrong seat to act.
- `playok_bridge.js:ingestTableTrickCards`: on first observation of a hand, if 2♣ is not
  among the newly played cards, `expectedLeader = decoded[0].seat` — the first card of
  whatever partial trick the reconnect landed in, which is generally not the trick leader.
  The beat that follows (`expectedSeat = leader + size`) then mis-attributes seats for
  the whole trick, and the completed trick is published with a wrong `leader` — which
  `api.rs` trusts to replay voids/points/history (`api.rs:591-630`), and which can make
  `PreparedBelief::prepare` reject the view (`neural_belief.rs:227-240` turn-order check),
  silently dropping the neural sampler for the rest of the hand.

**Fix:** in `api.rs`, when `missing_tricks > 0` and there is no current trick, take the
leader from the 2♣ holder if known, else mark the view's leader as unknown and let the
samplers pool 2♣ (Bug 6's lock) rather than asserting seat 0. In the bridge, if 2♣ is
absent from a *first* partial trick, do not guess: publish `current_trick: null` and
only start `completedTricks` at the next trick boundary (the Rust reconnect path already
tolerates missing earlier tricks — `sampler.rs` partial-pool branch).

---

## BUG 10 — MEDIUM — `ml/obs.py::decode_batch` writes `opening = −1` (→ 255) into a 5-row global table; Rust rejects the same record

**Files:** `ml/obs.py:570-575,760-770`, `src/ml/obs.rs:920-929` (`push_globals` debug_assert)

`decode_batch` sets `opening = −1` when byte 26 is 255, then unconditionally writes
`g[p1, 51] = opening[p1]` for phase-1 records. Global 51's table has 5 rows (0..4), so a
phase-1 record with the unavailable sentinel either indexes row 255 in `sparse_csr`
(silently aliasing into the next global's rows — bag sums are order-free, so this is a
silent feature corruption, not a crash) or, via `record_to_canonical`, produces
`g[51] = None`. Rust `from_record_128` rejects phase-1 `opening_rel = 255` outright
(`obs.rs:455-460`). So the batch decoder accepts (and corrupts) records the canonical
decoder rejects — the exact class of Rust↔Python mismatch the parity suite is supposed
to catch, in the one place it cannot run here (no numpy in this env — see baseline).

**Fix:** in `decode_batch`, mirror Rust: raise/flag phase-1 rows with `opening_raw == 255`
instead of writing −1; in `sparse_csr`, assert `globals < GLOBAL_TABLE_SIZES` per column
(the Rust side only `debug_assert`s this, so release WASM silently overruns the bag the
same way — promote to a hard check in both).

---

## BUG 11 — LOW-MEDIUM — Extension: several small desync / robustness items

1. **Lobby snapshot hardcodes 75pt-incompatible target.** `playok_bridge.js:1776` —
   the no-table snapshot returns `target_score: 100` while every PlayOK table is 75
   (`objective: "playok_pairwise"` is correct). `content.js:766,1137,1596` uses
   `state.target_score || 100` for moon-choice and hand-log records, so a moon choice
   computed in the lobby/waiting window is evaluated at the wrong target.
2. **Hand-ID reuse across matches on a recycled table ID.** `content.js:984`
   (`site:tableId:handSerial`, `handSerial` resets to 0 when `tables.delete(tid)` at
   `playok_bridge.js:74`/op 74 recreates the table) collides with the previous match's
   first hand; `flushActiveHandLog`'s `id === lastLoggedHandId` guard (`content.js:1038`)
   then drops the new hand's log entirely. Include a match epoch (e.g. `joinedAt`)
   epoch (e.g. `joinedAt`) in the ID.
3. **Unguarded `chrome.runtime.lastError` in an async callback.** `content.js:1063` —
   inside the `sendMessage` callback, `chrome.runtime.lastError` is read without the
   `chrome.runtime &&` guard used everywhere else (`content.js:238,619,656`); after
   extension invalidation `chrome.runtime` is undefined and this throws inside the
   callback (uncaught, not a rejection — the hand log is lost).
4. **`executePlay` silently substitutes the first legal card** (`playok_bridge.js:1955-1958`)
   when the requested card is not in the W-derived legal list. If the W list is stale
   (it is rebuilt only on `tag14/subType 0` events), the HUD's intended card is replaced
   by `legal_moves[0]` without any event — a silent wrong move. Log/emit instead.
5. **New-match detection in op 88 does not reset hand state.** `playok_bridge.js:858-880`:
   `!prevInGame → nowInGame` clears pass-dir inference state but not `completedTricks`,
   `passedOut`, `seenPlayedCodes` or `handSerial`; the op-90 new-deal detector
   (`:1100-1140`) is the only thing standing between a new match and a stale
   `completedTricks` from the last hand of the previous match if the first 13-card
   packet arrives with `prevHandLen == 13` and no tricks seen yet.
6. **`PatchedWebSocket.prototype = NativeWebSocket.prototype`** (`playok_bridge.js:2085`)
   while returning the native instance — cosmetic, but `instanceof WebSocket` checks in
   page code will fail for the patched constructor.

---

## BUG 12 — LOW — GPU encoder: explicit-seat path zeroes the legal plane

**File:** `ml/gpu_env.py:450-452`

```python
legal_mask = legal_mask_gpu(state) if seat is None else torch.zeros_like(my_hand)
```

When a caller passes an explicit `seat` (any POV other than `current_actor`), the legal
plane (dense columns 156-207), the tactical features (multiplied by `legal_mask` at
`gpu_env.py:654`), and `dense_208` all become zero, whereas Rust `CanonicalObs::from_player_view`
(`obs.rs:171-176`) always computes the legal mask for `view.seat` regardless of whose turn
it is. Training/inference code that rotates POVs through this path silently trains on
legal-less observations. All current in-repo callers pass `seat=None` or an explicit
`legal_mask`, so this is latent — fix by computing `legal_mask_gpu` for the requested
seat's hand/turn context instead of zeroing.

---

## Checked and found clean (no bug) — so the above are not "everything is broken"

- **Sparse bag layout, global table sizes, score `+32768` encoding, ordinal/actor planes,
  domain singleton for known passed-out cards:** identical across `src/ml/obs.rs:870-990`,
  `ml/obs.py:73-95,489-530`, `ml/obs.py:767-830` (`sparse_csr` order = Rust sorted-joint
  order because joint index is monotonic in card id), and `ml/gpu_env.py:465-490`.
- **24 tactical features:** `src/bots/nnue.rs:1008-1185` vs `ml/gpu_env.py:547-655` —
  lowest-winner / highest-ducker between-rank masks, `opp_behind_void` range
  (`1..=3−trick_len`), moon-alert and QS-live definitions all match.
- **286 pass triples & 16 interaction features:** lexicographic enumeration and all 16
  features match across `nnue.rs:1375-1426`, `gpu_env.py:68-79`, `gpu_models.py:368-405`;
  pair-row `dir*1326 + j(j−1)/2 + i` matches (`nnue.rs:65-74`, `gpu_models.py:317-320`).
- **Factored 144 value head / utility cache:** component index `(w*4+q)*9+k`, class/component
  masking and `G/M` composition (`nnue.rs:647-740, 900-1000`) match the GPU loss's
  masking (`gpu_models.py:480-555`); `HEART_P` tables are the same constants.
- **MH sampler proposal ratios** (2-swap and 3-cycle reverse-cardinality terms,
  `sampler.rs:790-880`): algebraically correct; the per-opponent LL decomposition sums
  exactly to the full LL (there is a unit test at `sampler.rs:2020-2050`).
- **Endgame bounds/Korf/Parent-UB machinery** (`endgame.rs:1600-2050`): the pair-UB
  Korf condition and the `moon_mask`/`qs_lump` envelope are sound as upper bounds —
  the exactness bugs are the two in Bugs 2 and 4, not the pruning bounds.
- **Utility table interpolation** (`utility.rs:180-330`): Kuhn simplex, tie-averaging
  and the `(0,100)` / `sum ≤ 100` invariants are as documented; per-objective tables
  are correctly selected in `match_scores_utility_for`.

---

## Highest-impact summary

1. **Bug 1 (simulator −26 vs optimal branch)** — the engine optimises a different moon
   game than the one it simulates/trains on. Fix first; it invalidates the meaning of
   every PlayOK moon data point.
2. **Bug 2 (endgame last-trick WTA)** — every exact-DD value under PlayOK that passes
   through a mid-trick final trick is wrong, and is TT-cached as "exact".
3. **Bug 3 (WTA marginals in heuristic endgame passing)** — the bust-help/QS-flush pass
   logic the PlayOK75 game most needs is computed on the wrong objective's table.
4. **Bug 4 (solo-suit pruning + TT aliasing)** — the "exact" solver silently discards
   optimal sloughs; fix by narrowing the symmetry to truly isomorphic suits.
5. **Bug 5 (determinized pass state)** — PIMC's moon-pass defence and WatchMoon never
   engage inside rollouts, so rollout opponents are systematically weaker against moons
   than real opponents.

*Report written to `ml/opt_reviews/muse_ember_bug_hunt.md`. No source files were modified.*
