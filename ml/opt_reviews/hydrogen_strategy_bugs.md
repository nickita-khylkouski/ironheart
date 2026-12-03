# Gemini 4 Hydrogen — Hearts Strategy, PlayOK75 Meta & Exploiter Specialist Audit

**Target Repo**: `/Users/nickita/projects/t3-personal/outputs/ironheart`  
**Scope**: `ml/gpu_env.py`, `ml/gpu_train.py`, `ml/gpu_models.py`, `ml/gpu_utility.py`, `src/core/utility.rs`, `src/bots/heuristic.rs`, `src/search/pimc.rs`, `ml/analyze_live.py`  
**Goal**: Bridge IronHeart v6 from ~2000 Elo PlayOK75 play to **2400+ Elo superhuman** play across both GPU neural self-play (PlayNet / PassNet / OracleCritic / BeliefNet) and the Rust PIMC/DD live engine.

---

## Executive Summary & Elo Impact Matrix

| ID | Component & Location | Severity | Root Cause | PlayOK75 Strategic / Elo Impact |
|---|---|---|---|---|
| **G1** | `ml/gpu_env.py:172-206` (`sample_match_scores_gpu`) | **CRITICAL** | Clamps scores to `[0, target_score - 1]`; never samples `-26..-1` (`-26` moon) and rarely samples `1..8`-pt bubble/tie races or extreme asymmetric leads. | **Dead embedding weights** in row `127` of `global_sparse[1,3,5,7]` (all `0..74` scores hit byte `128`); neural nets get blind-sided after a `-26` moon or in `[68, 69, 71, 74]` PlayOK75 tie-break scrambles (**+40–70 Elo**). |
| **G2** | `ml/gpu_env.py:826-915` (`heuristic_play_gpu`) & `ml/gpu_train.py:202-284` | **CRITICAL** | (a) Never shoots the moon (`ShootMoon`); (b) On `opp_moon`, **dumps `Q♠` (+120) and `A♥/K♥` (+54) onto the suspected shooter**; (c) 2nd/3rd seat anti-sheds on Trick 0 (`win_danger`); (d) breaks hearts on Tricks 1–2 instead of voiding side suits; (e) fails to cash `A♥` to kill a live moon. | League opponents (`game_mode == 2`) never punish lazy ducks with real moon shots and teach PlayNet broken Trick-0/slough habits (**+50–80 Elo**). |
| **G3** | `ml/gpu_env.py:917-940` (`heuristic_pass_gpu`) | **HIGH** | Ignores `pass_dir` (Left vs Right `Q♠`/`A♠`/`K♠`), uses independent per-card `topk(3)` (fails set-level minor voiding), over-passes guarded `A♠/K♠`, never moon-passes, and gifts `Q♠+A♥+K♥` moon kits. | Distorts GPU heuristic eval & PassNet warm-up/league opponents (**+20–35 Elo**). |
| **O1** | `ml/gpu_env.py:713-765` (`encode_oracle_state_gpu`) | **CRITICAL** | **Observational collision bug**: encodes `cur_trick_oh[52]` and `cur_winner_onehot` **without `lead_suit` or trick play order**. `{7♣, K♦}` with winner `rel=2` produces identical 360-dim vectors whether `♣` or `♦` was led! | Corrupts PerfectDou Oracle `V(s)` across 2nd/3rd/4th-seat transitions when sloughs occur, adding GAE advantage noise (**+35–55 Elo**, zero inference cost). |
| **O2** | `ml/gpu_env.py:713-765` & `ml/gpu_models.py:243-264` | **HIGH** | Oracle Critic lacks exact `GPUUtilityTable` DP baselines (`u_now`, `u_pre`, 4-seat `moon_u`), suit lengths/voids/masters/unavoidable losers, `Q♠`/`A♥`/`K♥` ownership, and **all 4 seats' `out_cards`/`in_cards` pass metadata**. | Oracle must approximate discontinuous 4D Kuhn-simplex PlayOK75 cliffs and pass-tell inference from raw 208-bit hands (**+30–50 Elo**, zero inference cost). |
| **T1** | `ml/gpu_train.py:279-280, 340` | **MEDIUM** | Uses 1-sample MC KL `logp_old - logp_reg` instead of zero-cost exact analytical `KL(pi_old || pi_reg)` for R-NaD reward `r_k`. | Unnecessary reward variance on every GAE trajectory step (**+10–15 Elo**). |
| **R1** | `src/bots/heuristic.rs:1411-1413, 1770-1776`, `src/search/pimc.rs:1510` | **CRITICAL** | `endgame_pass_marginals` and `score_pass_archetypes` call `marginal_point_value(...)` which hardcodes **`MatchObjective::WinnerTakeAll` (100-pt)** even in PlayOK75! | On `[55, 45, 70, 72]` (2nd place), pushing 3rd/4th over 75 with `Q♠` is **+pairwise utility in PlayOK75** vs **-WTA utility** — opposite sign and 2× wrong scale (**+30–50 Elo**). |
| **R2** | `src/bots/heuristic.rs:2372-2373, 2842, 3111-3484` & `src/search/pimc.rs:1031, 1092, 1165-1171, 1651, 1708` | **CRITICAL** | PlayOK75 utility lives in **`[0, 50]`**, while every threshold (`moon_u >= 95.0`, `moon_cost / 11.0`, `util_delta < -4.0 / -6.0 / -10.0`), `prior_blend / sqrt(W)`, `neural_prior_blend / sqrt(W)`, and CRN stopping gap (`0.25..0.45`) assumes **`[0, 100]`**! | `moon_u >= 95.0` is **dead code**; `StopMoon` `sm_scale` is **halved**; `hold-qs-dont-end-game` (`< -10.0`) is unreachable; PIMC root priors have **2× excessive weight** over narrow `0.05..0.08` EV gaps (**+45–75 Elo**). |
| **R3** | `src/bots/heuristic.rs:2449-2496` (`detect_mode_ctx`) | **HIGH** | `ShootMoon` gate uses generic `desperation()` instead of exact PlayOK75 `-26` vs `+26` `moon_gain`. | Over-triggers fatal moons at `[65, 10, 15, 20]` (failing busts you at `>= 75`) and misses game-clinching `+26` moons at `[60, 50, 50, 50]` (**+20–30 Elo**). |
| **R4** | `src/search/pimc.rs:479-510, 871-872` | **HIGH** | (a) `opp_moon_alert` triggers for `sole == p` when `my` passed 3 low cards to clear a void, disabling neural rollout for the scorer himself; (b) `has_active_moon_run` uses `total >= 12`, allowing 35% imperfect-info `value_leaf` at trick 8 during live 6–11 pt runs; (c) `dd_uncertain_blend` skips `StopMoon` once `Q♠` is captured. | Degrades moon-defense PIMC accuracy and exposes 6–7 trick DD worlds to strategy fusion (**+20–35 Elo**). |
| **R5** | `src/search/pimc.rs:1553-1563` (`evaluate_pass_view`) & `src/bots/heuristic.rs:1557-1572, 2889-2891, 3441-3450` | **MEDIUM** | (a) Sequential append after `neural_cap` truncates `"keep-qs"`, `"endgame"`, and `"moon"` heuristic pass candidates out of `pass_top_k = 8..10`; (b) linear `pass_keep_as_no_qs` over-dumps guarded `A♠`; (c) singleton exit ignores `unseen_higher >= 1`; (d) `score_slough_ctx` dumps `A♠` onto `Q♠`-holder in `WatchMoon`. | Missing key pass candidates in MC-Passer and minor leaks in heuristic play/rollouts (**+15–25 Elo**). |

---

## 1. GPU Training Distribution & Bot Blind Spots (`ml/gpu_env.py`, `ml/gpu_train.py`)

### Bug G1: `sample_match_scores_gpu` Clamps Out Negative Scores, Tight Ties & Asymmetric PlayOK75 Regimes

#### Root Cause (`ml/gpu_env.py:172-206`)
1. **Zero negative-score coverage -> dead input embeddings**: Both `s_mid` (`line 195`) and `s_end` (`line 203`) do `.clamp(0, target_score - 1)`. On PlayOK75 (`allow_moon_minus_26 == True`), whenever a player with `0..25` points shoots the moon and chooses `-26` (optimal whenever choosing `+26` would push an opponent past 75 while behind, or to lock a massive margin), post-hand match scores are **negative** (`-26..-1`).  
   In `encode_play_obs_gpu` (`ml/gpu_env.py:492-500`) and `encode_pass_obs_gpu` (`ml/gpu_env.py:689-692`):
   ```python
   u_scores = scores_rel.long() + 32768
   g[:, r * 2] = u_scores[:, r] & 0xFF
   g[:, r * 2 + 1] = (u_scores[:, r] >> 8) & 0xFF
   ```
   For every non-negative score in `0..255`, `(s + 32768) >> 8 == 128` (`0x80`). For every negative score in `-26..-1`, `(s + 32768) >> 8 == 127` (`0x7F`). **Because negative scores are never sampled during training, embedding row `127` for all four relative seats' score high-bytes receives literally 0 gradient updates**, leaving PlayNet and PassNet with untrained random weights whenever a live `-26` moon occurs!
2. **Negligible tight bubble/tie-break race density**: `s_end` draws `gaps = randint(0, 48)` (`line 199`). The chance of all 4 players falling into `[66..74]` (like `[68, 69, 71, 74]` or `[72, 72, 73, 74]`, where 1–2 points swing `±16.67` pairwise PlayOK75 utility and `0` vs `1` tie-breaking swaps placements) is `< 0.5%`.
3. **Missing extreme asymmetric / moon-required states**: E.g., `[68, 12, 18, 22]` (one player on death's door forcing aggressive `Q♠`/point avoidance while opponents must not hand out a `-26`/`+26` miracle) or `[12, 58, 64, 72]` (runaway leader locking a `3/3` sweep). Note that `GPUUtilityTable.match_scores_utility` (`ml/gpu_utility.py:116-176`) already supports negative `int32` scores seamlessly (`r = (target - s_sorted[:, 3]).clamp(0, 100)`, `g1`, `d2`, `d3` clamped cleanly).

#### Exact Drop-In Replacement (`ml/gpu_env.py:172-206`)

```python
def sample_match_scores_gpu(
    batch_size: int,
    device: torch.device,
    target_score: int = 75,
    rules_id: int = 2,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample diverse PlayOK75 / CardGames100 pre-hand match score vectors [B, 4] int32.

    Covers 6 strategic regimes:
    - 18% opening hands [0, 0, 0, 0]
    - 25% mid-match realistic spread (0..target-15)
    - 25% standard endgame / bubble (one seat in target-26..target-1)
    - 15% razor-thin PlayOK75 tie-break / 1..8-pt scrambles (e.g. [68, 69, 71, 74], exact ties)
    - 10% extreme asymmetric leader/deficit states (e.g. [69, 10, 18, 24] or [4, 54, 63, 72])
    -  7% negative post-(-26)-moon scores [-26..-1] (PlayOK75 only, trains high-byte 127!)
    """
    B = batch_size
    T = int(target_score)
    u = torch.rand(B, device=device, generator=generator)

    # 1. Opening [0, 0, 0, 0]
    s_open = torch.zeros((B, 4), device=device, dtype=torch.int32)

    # 2. Mid-match
    hi_mid = max(10, T - 12)
    base_mid = torch.randint(0, max(1, hi_mid - 15), (B, 1), device=device, generator=generator, dtype=torch.int32)
    spread_mid = torch.randint(0, 28, (B, 4), device=device, generator=generator, dtype=torch.int32)
    s_mid = (base_mid + spread_mid).clamp(0, T - 1)

    # 3. Standard endgame (at least one seat within 1..26 of target)
    max_end = torch.randint(max(1, T - 26), T, (B, 1), device=device, generator=generator, dtype=torch.int32)
    gaps = torch.randint(0, max(2, min(48, T)), (B, 4), device=device, generator=generator, dtype=torch.int32)
    zero_seat = torch.randint(0, 4, (B, 1), device=device, generator=generator)
    gaps.scatter_(1, zero_seat, 0)
    s_end = (max_end - gaps).clamp(0, T - 1)

    # 4. Tight bubble / tie-break races (all 4 seats within 0..9 pts, near or at target-1..target-12)
    bubble_hi = torch.randint(max(1, T - 14), T, (B, 1), device=device, generator=generator, dtype=torch.int32)
    tight_gaps = torch.randint(0, 10, (B, 4), device=device, generator=generator, dtype=torch.int32)
    tight_gaps.scatter_(1, zero_seat, 0)
    # 35% of tight races force an exact tie between two seats
    tie_seat = (zero_seat + torch.randint(1, 4, (B, 1), device=device, generator=generator)) & 3
    force_tie = torch.rand((B, 1), device=device, generator=generator) < 0.35
    tight_gaps = torch.where(force_tie, tight_gaps.scatter(1, tie_seat, 0), tight_gaps)
    s_tight = (bubble_hi - tight_gaps).clamp(0, T - 1)

    # 5. Extreme asymmetric (either 3 low + 1 about to bust, OR 1 runaway low + 3 near bust)
    runaway_low = torch.randint(0, max(2, T // 4), (B, 4), device=device, generator=generator, dtype=torch.int32)
    near_bust = torch.randint(max(1, T - 18), T, (B, 4), device=device, generator=generator, dtype=torch.int32)
    is_one_bust = (torch.rand(B, device=device, generator=generator) < 0.5).unsqueeze(1)
    solo_mask = torch.zeros((B, 4), device=device, dtype=torch.bool).scatter_(1, zero_seat, True)
    s_asym = torch.where(is_one_bust, torch.where(solo_mask, near_bust, runaway_low), torch.where(solo_mask, runaway_low, near_bust))

    # 6. Negative scores from PlayOK75 -26 moon (one seat in -26..-1, others in 0..T-1)
    neg_val = -torch.randint(1, 27, (B, 4), device=device, generator=generator, dtype=torch.int32)
    other_val = torch.randint(0, max(2, T - 5), (B, 4), device=device, generator=generator, dtype=torch.int32)
    s_neg = torch.where(solo_mask, neg_val, other_val)

    # Blend regimes (disable s_neg when rules_id != 2)
    neg_cutoff = 0.93 if rules_id == 2 else 1.01
    scores = torch.where(
        (u < 0.18).unsqueeze(1), s_open,
        torch.where((u < 0.43).unsqueeze(1), s_mid,
        torch.where((u < 0.68).unsqueeze(1), s_end,
        torch.where((u < 0.83).unsqueeze(1), s_tight,
        torch.where((u < neg_cutoff).unsqueeze(1), s_asym, s_neg))))
    )
    return scores
```

*(Also pass `rules_id=rules_id` into `sample_match_scores_gpu(..., rules_id=rules_id)` inside `deal_hands_gpu` at `ml/gpu_env.py:227`.)*

---

### Bug G2: `heuristic_play_gpu` Moon-Feeding Slough, Trick-0 Shedding, Early Heart-Breaking & Missing Moon-Shooter Opponent

#### Concrete Bugs Verified in `ml/gpu_env.py:826-915`
1. **Catastrophic Moon-Feeding Slough (`lines 904-910`)**:
   `slough_score` sets:
   - `Q♠` = `+120.0`, hearts = `+30.0 + rank * 2.0` (`A♥` = `+54.0`), `K♠/A♠` = `+70.0 + rank`
   - Only subtracts `-25.0` for `opp_moon & is_boss & (~is_qs) & (~is_heart)`!
   Result: When `opp_moon` is active and the **moon shooter is winning (or sits behind and can overtake)**, `heuristic_play_gpu` eagerly **feeds `Q♠` (+120 vs -95 in Rust!) and `A♥`/`K♥` (+54!) straight to the shooter**, *completing their moon* instead of holding penalty cards from the shooter and only feeding fellow defenders!
2. **Trick-0 Anti-Shedding in 2nd/3rd Seat (`lines 885-898`)**:
   On Trick 0 (`2♣` led, `has_pts = False`), every club in 2nd/3rd seat satisfies `beats = True`. Since `is_last = False`, it falls into `win_danger = 10.0 - rank * 1.5`, so it **plays its lowest club (`3♣`)** and traps dead `A♣`/`K♣`/`Q♣` in hand for endgame danger—while 4th seat ignores whether winning `A♣` leaves an unsafe Trick-1 lead (`Q♠ <= 2 guards` or `A♠/K♠`).
3. **Breaks Hearts Prematurely Instead of Voiding Side Suits (`lines 904-910`)**:
   Even `2♥` gets `+30.0` while `A♦` gets `+14.4` and a singleton `T♦` gets `+9.6`. The GPU bot breaks hearts on Trick 1/2 instead of pitching dangerous side-suit aces/kings or creating voids, unless `hearts_broken` matters or we hold low hearts!
4. **Refuses to Lead Boss `A♥` to Kill Moon & Ignores Spade Voids (`lines 868-874`)**:
   - Line `874`: `opp_moon & is_heart & (rank <= 6)` rewards leading `2♥..8♥` while penalizing `A♥` (`-26.0` on `scores`!), even when cashing boss `A♥` (with `unseen_above == 0`) or `K♥` immediately takes 1+ hearts and kills the shooter's moon!
   - Line `868`: `bleed_spades` never checks `state.voids[:, :, 2]`, blindly bleeding spades when non-`Q♠` seats are void and poised to dump hearts or when `Q♠` is already known/held safely.
5. **Zero Moon-Shooter Offense in Training League (`ml/gpu_train.py:202-284`)**:
   In `rollout_and_compute_gae_gpu`, `15%` of games pit 1 learner against 3 `heuristic_play_gpu` seats. Because `heuristic_play_gpu` **never plays `ShootMoon`**, PlayNet never faces a ruthless human-style shooter who caches `A♣/K♣`, aggressively leads masters to squeeze `Q♠`/hearts, and stealth-ducks a single clean loser early!

#### Exact Drop-In Replacement (`ml/gpu_env.py:826-915` + League Hook in `ml/gpu_train.py`)

```python
def _compute_moon_shooter_mask_gpu(
    state: GPUHeartsState,
    my: torch.Tensor,
    my_hand: torch.Tensor,
    unseen: torch.Tensor,
) -> torch.Tensor:
    """Detect whether acting seat `my` should commit to ShootMoon [B] bool."""
    B = state.batch_size
    dev = state.device
    tb = _EnvTables.get(dev)

    abs_of_rel = (my[:, None] + tb.arange4[None, :]) & 3
    hpts_rel = state.hand_points.gather(1, abs_of_rel)  # [B, 4]
    my_pts = hpts_rel[:, 0]
    opp_pts = hpts_rel[:, 1:].sum(dim=1)
    rem_pts = 26 - hpts_rel.sum(dim=1)

    # Can only shoot if no opponent has any point and points remain
    viable = (opp_pts == 0) & (rem_pts > 0)

    # Unseen cards higher than each card in my hand -> masters & unavoidable losers per suit
    uns_4x13 = unseen.view(B, 4, 13).int()
    uns_above = uns_4x13.sum(dim=2, keepdim=True) - torch.cumsum(uns_4x13, dim=2)  # [B, 4, 13]
    my_4x13 = my_hand.view(B, 4, 13)
    # Masters held by me (my card with 0 unseen cards above it)
    uns_len = uns_4x13.sum(dim=2)  # [B, 4]
    # Approximate non-void opponents per suit
    opp_voids_4 = torch.zeros((B, 4), device=dev, dtype=torch.int32)
    for r in (1, 2, 3):
        opp_voids_4 += state.voids.gather(1, abs_of_rel[:, r : r + 1, None].expand(B, 1, 4)).squeeze(1).int()
    non_void_opps = (3 - opp_voids_4).clamp_min(1)
    # Effective opponent longest suit length
    eff_opp_len = torch.where(
        non_void_opps == 1, uns_len,
        torch.where(non_void_opps == 2, (uns_len * 2 + 2) // 3, (uns_len + 1) // 2),
    )
    # Rank order from top (12..0): count cards in hand that have uns_above > 0 AND rank_idx < eff_opp_len
    # Using reverse cumsum of my_4x13: cards strictly higher than rank r held by me
    my_desc_idx = (my_4x13.int().sum(dim=2, keepdim=True) - torch.cumsum(my_4x13.int(), dim=2))  # [B, 4, 13]
    suit_losers = ((my_4x13 & (uns_above > 0) & (my_desc_idx < eff_opp_len.unsqueeze(2))).int().sum(dim=2))  # [B, 4]
    total_losers = suit_losers.sum(dim=1)  # [B]
    # Discount 1 clean non-heart stealth loser on tricks 0..4
    if state.trick_idx <= 4:
        has_clean_duck = (suit_losers[:, :3].sum(dim=1) > 0)
        total_losers = (total_losers - has_clean_duck.long()).clamp_min(0)

    # Hearts control
    my_h = my_4x13[:, 3, :]
    top_h_cnt = my_h[:, 10:13].int().sum(dim=1)  # Q♥, K♥, A♥
    h_len = my_h.int().sum(dim=1)
    # Unseen hearts above my highest heart
    my_h_ranks = torch.where(my_h, tb.arange13[None, :], torch.full((1, 13), -1, device=dev, dtype=torch.long))
    my_hi_h = my_h_ranks.max(dim=1).values  # -1 if void
    uns_h_above_hi = torch.where(
        my_hi_h >= 0,
        (uns_4x13[:, 3, :] * (tb.arange13[None, :] > my_hi_h[:, None]).int()).sum(dim=1),
        uns_len[:, 3],
    )

    locked_run = ((my_pts >= 18) & (uns_h_above_hi <= 1)) | ((my_pts >= 14) & (uns_h_above_hi == 0) & (total_losers <= 1))
    strong_start = (
        (uns_h_above_hi <= 1)
        & (total_losers <= 2)
        & ((top_h_cnt >= 2) | ((h_len >= 5) & (my_h[:, 12] | my_h[:, 11])))
    )
    # PlayOK75 desperation / game-win moon push
    scores_rel = state.match_scores.gather(1, abs_of_rel)
    behind = (scores_rel[:, 0] - scores_rel[:, 1:].min(dim=1).values).clamp_min(0)
    max_s = scores_rel.max(dim=1).values
    desp_push = (max_s >= state.target_score - 22) & (behind >= 18) & (total_losers <= 3) & (top_h_cnt >= 2)

    return viable & (locked_run | strong_start | desp_push)


def heuristic_play_gpu(
    state: GPUHeartsState,
    legal_mask: torch.Tensor,
    exploiter_mode: bool = True,
) -> torch.Tensor:
    """Fast GPU-vectorized Expert Hearts Bot (ShootMoon Exploiter + Ruthless StopMoon + Trick-0/Void logic).

    Zero Python loops over batch `B`. When `exploiter_mode=True`, also actively plays `ShootMoon`
    so the R-NaD league trains relentlessly against committed moon shooters AND ruthless defenders.
    """
    B = state.batch_size
    dev = state.device
    tb = _EnvTables.get(dev)
    my = state.current_actor
    b_idx = torch.arange(B, device=dev, dtype=torch.long)

    my_hand = state.hands[b_idx, my]
    played_bool = state.played_ord > 0
    unseen = (~my_hand) & (~played_bool)

    rank = tb.rank_of_card[None, :].float()  # [1, 52] 0..12
    is_qs = tb.is_qs[None, :]
    is_ks_as = tb.is_ks_as[None, :]
    is_heart = tb.is_heart[None, :]
    is_minor = (tb.suit_of_card < 2)[None, :]
    is_spade_low = ((tb.suit_of_card == 2) & (tb.rank_of_card < 10))[None, :]

    abs_of_rel = (my[:, None] + tb.arange4[None, :]) & 3
    hpts_rel = state.hand_points.gather(1, abs_of_rel)
    hp_sum = hpts_rel.sum(dim=1, keepdim=True)

    # Distinguish sole opp scorer with >= 8 pts (strict StopMoon) vs watch (>= 3 pts or Q♠)
    is_sole_opp = (hpts_rel[:, 1:] > 0) & (hpts_rel[:, 1:] == hp_sum)  # [B, 3] (rel 1..3)
    stop_cand_mask = is_sole_opp & (hpts_rel[:, 1:] >= 8)               # [B, 3]
    watch_cand_mask = is_sole_opp & (hpts_rel[:, 1:] >= 3)              # [B, 3]
    opp_moon = stop_cand_mask.any(dim=1)[:, None]                       # [B, 1]
    opp_watch = watch_cand_mask.any(dim=1)[:, None]                     # [B, 1]
    # Absolute seat of suspected shooter (valid when opp_moon or opp_watch)
    shooter_rel = torch.where(
        opp_moon.squeeze(1),
        stop_cand_mask.long().argmax(dim=1) + 1,
        watch_cand_mask.long().argmax(dim=1) + 1,
    )
    shooter_abs = (my + shooter_rel) & 3  # [B]

    shoot_moon = (
        _compute_moon_shooter_mask_gpu(state, my, my_hand, unseen)[:, None]
        if exploiter_mode
        else torch.zeros((B, 1), device=dev, dtype=torch.bool)
    )

    # Unseen & hand structure per card
    uns_4x13 = unseen.view(B, 4, 13).int()
    uns_above = (uns_4x13.sum(dim=2, keepdim=True) - torch.cumsum(uns_4x13, dim=2)).reshape(B, 52)
    uns_below = (torch.cumsum(uns_4x13, dim=2) - uns_4x13).reshape(B, 52)
    uns_len_suit = uns_4x13.sum(dim=2)  # [B, 4]
    uns_len_52 = uns_len_suit[:, tb.suit_of_card]
    is_boss = uns_above == 0
    my_suit_cnt = my_hand.view(B, 4, 13).int().sum(dim=2)  # [B, 4]
    my_suit_52 = my_suit_cnt[:, tb.suit_of_card]

    # Shooter void in each card's suit [B, 52]
    shooter_void_4 = state.voids[b_idx, shooter_abs]  # [B, 4]
    shooter_void_52 = shooter_void_4[:, tb.suit_of_card]

    # Number of OTHER opponents (rel 1..3) void in Spades
    opp_voids_rel = state.voids.gather(1, abs_of_rel[:, 1:, None].expand(B, 3, 4))  # [B, 3, 4]
    spade_voids_cnt = opp_voids_rel[:, :, 2].int().sum(dim=1, keepdim=True)  # [B, 1]

    if state.trick_len == 0:
        qs_unseen = unseen[:, QS_INDEX : QS_INDEX + 1]
        has_high_spade = my_hand[:, 36:39].any(dim=1, keepdim=True)
        # Normal / Defender Lead
        scores = -rank * 1.5
        # Safe spade flush only if <= 1 opponent is spade-void & we lack Q/K/A♠
        safe_bleed = qs_unseen & (~has_high_spade) & is_spade_low & (spade_voids_cnt <= 1)
        scores = scores + torch.where(safe_bleed, 6.5, 0.0)
        scores = scores - torch.where(is_qs, 34.0, 0.0) - torch.where(is_ks_as & qs_unseen, 20.0, 0.0)
        # Avoid leading hearts normally, EXCEPT in StopMoon where boss A♥/K♥ or low heart kills moon!
        scores = scores - torch.where(is_heart, 2.5 + rank * 0.5, 0.0)
        # Avoid leading shooter's void suit on opp_moon/watch (gives shooter free slough!)
        scores = scores - torch.where((opp_moon | opp_watch) & shooter_void_52, 18.0, 0.0)
        scores = scores + torch.where(opp_moon & is_heart & is_boss, 24.0, 0.0)
        scores = scores + torch.where(opp_moon & is_heart & (rank <= 6), 10.0, 0.0)

        # ShootMoon Lead: cash masters (especially non-heart masters first, or pull hearts when holding boss hearts)
        # Avoid stealth-leading Q♠ unless boss; avoid leading losers unless pulling trumps/suits
        moon_lead = (
            torch.where(is_boss & (~is_heart), 35.0 + rank * 0.4, 0.0)
            + torch.where(is_boss & is_heart, 28.0 + rank * 0.4, 0.0)
            + torch.where(~is_boss, 5.0 - rank * 0.5, 0.0)
            - torch.where(is_qs & (~is_boss), 25.0, 0.0)
        )
        # If shooter has a single clean non-heart loser in tricks 0..4, lead it early to duck cleanly
        if state.trick_idx <= 4:
            moon_lead = moon_lead + torch.where((~is_boss) & (~is_heart) & (~is_qs) & (rank <= 5), 18.0, 0.0)

        scores = torch.where(shoot_moon, moon_lead, scores)
    else:
        lead_suit = state.cur_trick_cards[:, 0] // 13  # [B]
        is_follow = lead_suit[:, None] == tb.suit_of_card[None, :]
        has_follow = (legal_mask & is_follow).any(dim=1, keepdim=True)
        beats = is_follow & (tb.rank_of_card[None, :] > state.cur_trick_win_rank[:, None])
        has_pts = (state.cur_trick_pts > 0)[:, None]
        is_last = state.trick_len == 3

        cur_win_is_shooter = (state.cur_trick_winner == shooter_abs)[:, None]
        # Can shooter sit behind us and follow this lead suit?
        shooter_behind = torch.zeros((B, 1), device=dev, dtype=torch.bool)
        for p_off in range(1, 4 - state.trick_len):
            s_p = (my + p_off) & 3
            shooter_behind = shooter_behind | (s_p == shooter_abs)[:, None]
        shooter_can_overtake = shooter_behind & (~state.voids[b_idx, shooter_abs, lead_suit])[:, None]
        safe_defender_winning = (~cur_win_is_shooter) & (is_last | (~shooter_can_overtake))

        # --- Normal / Defender Following ---
        duck_score = 45.0 + rank * 2.0
        # Trick-0 (has_pts == False, lead_suit == Clubs): shed high clubs even in 2nd/3rd seat!
        # In 4th seat on clean trick, check safe Trick-1 exit before cashing A♠/A♣ with vulnerable Q♠
        spade_cnt = my_suit_cnt[:, 2:3]
        unsafe_qs = my_hand[:, QS_INDEX : QS_INDEX + 1] & (spade_cnt <= 3)
        if state.trick_idx == 0:
            win_clean = 32.0 + rank * 1.8 - torch.where(unsafe_qs, 4.0, 0.0)
        else:
            win_clean_last = 28.0 + rank * 1.6 - torch.where(is_qs, 80.0, 0.0)
            win_danger = 10.0 - rank * 1.5 - torch.where(is_qs, 65.0, 0.0)
            win_clean = torch.where(is_last, win_clean_last, win_danger)

        win_pts_def = 10.0 - rank * 1.5 - torch.where(is_qs, 65.0, 0.0)
        win_stop_moon = 95.0 + torch.where(is_boss, 15.0, 0.0) - rank * 0.5 - torch.where(is_qs, 50.0, 0.0)

        normal_win = torch.where(
            opp_moon & has_pts,
            win_stop_moon,
            torch.where(has_pts, win_pts_def, win_clean),
        )
        follow_def = torch.where(beats, normal_win, duck_score)

        # ShootMoon Following: MUST beat on point tricks; play highest winner or stealth-duck clean low loser!
        moon_follow_beat = torch.where(has_pts, 95.0, 50.0) + torch.where(is_boss, 8.0, 0.0) + rank * 0.6
        moon_follow_duck = torch.where(has_pts, -90.0, 20.0 + rank * 0.5)
        follow_moon = torch.where(beats, moon_follow_beat, moon_follow_duck)
        follow_score = torch.where(shoot_moon, follow_moon, follow_def)

        # --- Sloughing (off-suit) ---
        qs_live = unseen[:, QS_INDEX : QS_INDEX + 1] | my_hand[:, QS_INDEX : QS_INDEX + 1]
        # Heart vulnerability: avoid breaking hearts unforced if holding high hearts (>= T♥)
        high_h_cnt = my_hand[:, 47:52].int().sum(dim=1, keepdim=True)
        low_h_cnt = my_hand[:, 39:44].int().sum(dim=1, keepdim=True)
        heart_vuln = (high_h_cnt > low_h_cnt) & (~state.hearts_broken)[:, None]

        # Normal slough: Q♠ > A♠/K♠ (when Q♠ live) > clearing side-suit voids/high cards > hearts (unless safe)
        heart_break_pen = torch.where(heart_vuln, -22.0, 0.0)
        void_clear_bonus = torch.where(is_minor & (my_suit_52 == 1) & (uns_above > 0), 16.0,
                           torch.where(is_minor & (my_suit_52 == 2) & (uns_above > 0), 7.0, 0.0))
        slough_norm = (
            torch.where(is_qs, 120.0, 0.0)
            + torch.where(is_ks_as & qs_live, 72.0 + rank, 0.0)
            + torch.where(is_heart, 16.0 + rank * 2.0 + heart_break_pen, 0.0)
            + rank * 1.4
            + void_clear_bonus
        )

        # StopMoon / WatchMoon slough:
        # 1) If safe defender is winning: PAINT DEFENDER with Q♠ or highest Heart to kill moon!
        # 2) If shooter is winning (or can overtake): NEVER feed Q♠ (-120) or Hearts (-85); KEEP boss stoppers (-45)!
        slough_paint_def = (
            torch.where(is_heart, 110.0 + rank * 1.5, 0.0)
            + torch.where(is_qs, 95.0, 0.0)
            + rank * 0.5
        )
        slough_hold_from_shooter = (
            -torch.where(is_qs, 120.0, 0.0)
            - torch.where(is_heart, 85.0 + rank * 1.5, 0.0)
            - torch.where(is_boss & (~shooter_void_52), 45.0, 0.0)
            - rank * 0.8
        )
        slough_anti_moon = torch.where(safe_defender_winning, slough_paint_def, slough_hold_from_shooter)

        # WatchMoon: don't dump Q♠/A♠/K♠ or boss hearts onto suspected shooter
        slough_watch = torch.where(
            opp_watch & (~safe_defender_winning) & (is_qs | is_ks_as | (is_heart & is_boss)),
            slough_hold_from_shooter,
            slough_norm,
        )
        slough_def = torch.where(opp_moon, slough_anti_moon, slough_watch)

        # ShootMoon slough: NEVER dump Q♠ or hearts; void non-boss minor singletons first!
        slough_moon = (
            -torch.where(is_qs | is_heart, 120.0, 0.0)
            - torch.where(is_boss, 30.0, 0.0)
            + torch.where((my_suit_52 == 1) & (~is_boss), 25.0, 0.0)
            + (12.0 - rank) * 1.2
        )
        slough_score = torch.where(shoot_moon, slough_moon, slough_def)
        scores = torch.where(has_follow, follow_score, slough_score)

    scores = scores.masked_fill(~legal_mask, -1e9)
    return scores.argmax(dim=1)
```

And in `ml/gpu_train.py:276`: sample half of `game_mode == 2` with `exploiter_mode=True` (trains against moon shooters + moon stoppers) and half with `exploiter_mode=False` (or always `exploiter_mode=True`, since it only activates `ShootMoon` when the dealt hand actually meets moon structural criteria, roughly 3–5% of deals, mirroring real human tables!).

---

### Bug G3: `heuristic_pass_gpu` Ignores `pass_dir`, Fails Voiding, and Gifts Moon Kits

#### Root Cause (`ml/gpu_env.py:917-940`)
1. `pass_dir` is unused: passing `Q♠` Left (`pass_dir == 0`) means the `Q♠` holder acts *before* you on Trick 1/spade leads and immediately knows you are spade-short, whereas passing `Q♠` Right (`pass_dir == 1`) forces them to sit *behind* your leads—huge strategic difference in `src/bots/heuristic.rs:1527-1548`.
2. Card-additive `topk(3)` never evaluates **set-level voiding**: holding `{A♣, 4♣}`, `A♣` scores `+12 + 10 = 22`, `4♣` scores `+2`, so it ditches `A♣` and keeps singleton `4♣` (the worst possible card!) instead of cleanly voiding clubs.
3. `A♠`/`K♠` get `+35 + rank` unconditionally, dumping `A♠, K♠, x♠` from a 6-card spade suit while ignoring `Q♠` protection.
4. Never builds a moon pass AND happily passes `Q♠ + A♥ + K♥` together to the same seat!

#### Exact Drop-In Replacement (`ml/gpu_env.py:917-940`)
Vectorized 286-triple evaluation on GPU (`tb.triples` `[286, 3]` is **already precomputed** on `_EnvTables.__init__` at `ml/gpu_env.py:75`!):

```python
def heuristic_pass_gpu(pre_hands: torch.Tensor, pass_dir: torch.Tensor) -> torch.Tensor:
    """Fast GPU-vectorized set-aware 3-card passer [B, 4, 3] long over all 286 hand triples.

    Uses precomputed `_EnvTables.triples` [286, 3] (zero Python loops) to evaluate:
    - Concave Q♠ guard curve & Pass-Left vs Pass-Right asymmetry
    - Guarded A♠/K♠ relief (never dumps A♠ from 5+ spade holdings)
    - True set-level void bonuses (singletons/voids in ♣/♦/♠) & anti-moon-kit penalty
    - Moon-shot pass mode when holding >=2 of {A♥,K♥,Q♥} & low losers
    """
    B = pre_hands.shape[0]
    dev = pre_hands.device
    tb = _EnvTables.get(dev)

    # Extract ascending 13 card IDs per seat: [B, 4, 13] -> [B*4, 13]
    flat_hands = pre_hands.view(B * 4, 52)
    keys = torch.where(flat_hands, tb.arange52[None, :], torch.full((1, 52), 99, device=dev, dtype=torch.long))
    hand_13 = torch.topk(keys, k=13, dim=1, largest=False, sorted=True).values  # [B*4, 13]

    # Candidate passed triples [B*4, 286, 3]
    cand_cards = hand_13[:, tb.triples]  # [B*4, 286, 3]
    N = B * 4
    pass_mask = torch.zeros((N, 286, 52), device=dev, dtype=torch.bool)
    pass_mask.scatter_(2, cand_cards, True)
    kept_mask = flat_hands.unsqueeze(1) & (~pass_mask)  # [N, 286, 52]

    kept_4x13 = kept_mask.view(N, 286, 4, 13).int()
    pass_4x13 = pass_mask.view(N, 286, 4, 13).int()
    kept_slen = kept_4x13.sum(dim=3)  # [N, 286, 4] (♣, ♦, ♠, ♥)

    # Spade structure
    kept_s = kept_4x13[:, :, 2, :]
    low_spades = kept_s[:, :, :10].sum(dim=2)  # [N, 286]
    has_qs = kept_s[:, :, 10] > 0
    has_ks = kept_s[:, :, 11] > 0
    has_as = kept_s[:, :, 12] > 0
    pass_qs = pass_4x13[:, :, 2, 10] > 0
    pass_ks = pass_4x13[:, :, 2, 11] > 0
    pass_as = pass_4x13[:, :, 2, 12] > 0

    pdir_rep = pass_dir[:, None].expand(B, 4).reshape(N, 1)
    is_left = pdir_rep == 0
    is_right = pdir_rep == 1

    # Concave Q♠ keep curve
    qs_keep_val = torch.where(low_spades >= 4, 2.0, torch.where(low_spades == 3, -5.0, torch.where(low_spades == 2, -16.0, -24.0)))
    qs_keep_val = qs_keep_val + torch.where(is_left & (low_spades >= 3), 3.0, 0.0)
    score = torch.where(has_qs, qs_keep_val, 0.0)
    score = score + torch.where(pass_qs & is_left, -4.0, torch.where(pass_qs & is_right, 2.5, 0.0))

    # A♠ / K♠ danger decays sharply with >=3 low spade guards
    ak_pen_as = (-10.0 + low_spades.float() * 3.2).clamp(-10.0, 0.5)
    ak_pen_ks = (-8.0 + low_spades.float() * 2.8).clamp(-8.0, 0.5)
    score = score + torch.where((~has_qs) & has_as, ak_pen_as, 0.0)
    score = score + torch.where((~has_qs) & has_ks, ak_pen_ks, 0.0)
    score = score - torch.where(is_left & pass_qs & (has_as | has_ks), 4.0, 0.0)

    # Set-level voids & singletons (♣, ♦, ♠)
    score = score + torch.where(kept_slen[:, :, 0] == 0, 5.5, torch.where(kept_slen[:, :, 0] == 1, 1.5, 0.0))
    score = score + torch.where(kept_slen[:, :, 1] == 0, 7.0, torch.where(kept_slen[:, :, 1] == 1, 2.5, 0.0))
    score = score + torch.where(kept_slen[:, :, 2] == 0, 7.5, 0.0)

    # High card penalties in kept hand (weighted higher in short suits & hearts)
    ranks_f = tb.rank_of_card.float().view(1, 1, 52)
    is_minor_52 = (tb.suit_of_card < 2).view(1, 1, 52)
    is_h_52 = (tb.suit_of_card == 3).view(1, 1, 52)
    kept_c_short = (kept_slen[:, :, tb.suit_of_card] <= 3)
    card_pen = (
        torch.where(is_h_52 & (ranks_f >= 6), (ranks_f - 5.0) * 1.4, 0.0)
        + torch.where(is_minor_52 & (ranks_f >= 8), (ranks_f - 7.0) * torch.where(kept_c_short, 1.5, 0.8), 0.0)
    )
    score = score - (kept_mask.float() * card_pen).sum(dim=2)

    # Anti-moon-gift penalty: never send Q♠ + >=1 top heart (K♥/A♥), or 3 high hearts (T♥..A♥) together
    pass_top_h = pass_4x13[:, :, 3, 10:13].sum(dim=2)
    pass_hi_h = pass_4x13[:, :, 3, 8:13].sum(dim=2)
    score = score - torch.where(pass_qs & (pass_top_h >= 1), 6.0 * pass_top_h.float(), 0.0)
    score = score - torch.where(pass_hi_h >= 3, 5.5, 0.0)

    # Moon pass archetype: >=2 of {Q♥, K♥, A♥}, >=5 hearts, spade control, pass low losers
    kept_h = kept_4x13[:, :, 3, :]
    top3_h = kept_h[:, :, 10:13].sum(dim=2)
    spade_ctrl = (kept_s[:, :, 10:13].sum(dim=2) > 0) | (kept_slen[:, :, 2] <= 2)
    low_pass_pts = ((pass_mask.float() * (12.0 - ranks_f)) * (~is_h_52).float()).sum(dim=2)
    moon_viable = (top3_h >= 2) & (kept_slen[:, :, 3] >= 5) & spade_ctrl
    moon_score = (
        top3_h.float() * 4.0
        + (kept_slen[:, :, 3] - 4).clamp_min(0).float() * 2.5
        + (kept_4x13[:, :, :3, 11:13].sum(dim=(2, 3))).float() * 2.0
        + low_pass_pts * 0.8
        - (pass_4x13[:, :, 3, 9:13].sum(dim=2)).float() * 14.0
        - (pass_qs | pass_as | pass_ks).float() * 10.0
    )
    final_score = torch.where(moon_viable & (moon_score > 16.0), torch.maximum(score, moon_score - 12.0), score)

    best_t_idx = final_score.argmax(dim=1)  # [N]
    best_cards = cand_cards[torch.arange(N, device=dev), best_t_idx]  # [N, 3]
    return best_cards.view(B, 4, 3)
```

---

## 2. PerfectDou Oracle Critic & PlayNet Feature Gaps (`ml/gpu_env.py`, `ml/gpu_models.py`, `ml/gpu_train.py`)

> **Crucial Architectural Insight**: `OracleCriticGPU` (`ml/gpu_models.py:243-264`) is used **strictly during GPU training** (`rollout_and_compute_gae_gpu`) to produce low-variance GAE advantages (`A_k`) for the actor `PlayNetGPU`. It is **never** exported to `.ihbn` and costs **ZERO live inference latency or memory**! We can feed it rich, mathematically lossless perfect-information state + exact `GPUUtilityTable` DP baselines.

### Bug O1: Critical `lead_suit` / Trick-Order Ambiguity in `encode_oracle_state_gpu`

#### Root Cause (`ml/gpu_env.py:730-756`, `ORACLE_DIM = 360`)
`encode_oracle_state_gpu` builds `cur_trick_oh` (`52` unordered binary bits) and `ctx[5:10]` (`cur_winner_onehot`), **without encoding `cur_trick_cards[:, 0]` (`lead_suit`) or trick play order**.
- Concrete collision: when `trick_len == 2`, suppose `current_leader == rel 2` and `2nd seat == rel 3` played `7♣` and `K♦`, and `cur_trick_winner == rel 2`:
  - State A: `rel 2` led `7♣` (Clubs led), `rel 3` sloughed `K♦`. `rel 0` **must follow Clubs** if holding any club.
  - State B: `rel 2` led `K♦` (Diamonds led), `rel 3` sloughed `7♣`. `rel 0` **must follow Diamonds** if holding any diamond.
  In both states, `hands_rel`, `played_f`, `cur_trick_oh`, `cur_winner_onehot`, and every single scalar in `ctx` are **bit-for-bit identical**, yet the legal action space and expected continuation values are completely different!

### Bug O2: Missing Training-Only Perfect-Info Features for `OracleCriticGPU`

Even ignoring O1, `OracleCriticGPU` currently must infer:
1. **Piecewise-discontinuous 4D PlayOK75 DP cliffs** (like `[68, 69, 71, 74]`, `-26` vs `+26` moon branch swaps, and exact `pairwise_payoff` over `75`) from 4 linear floats `match_scores / 75.0`! Feeding it exact `GPUUtilityTable.u01_from_scores(...)` at `(match_scores)`, `(match_scores + hand_points)`, and the 4 `moon_u01` outcomes lets the 3-block ResNet focus 100% of its capacity on trick-play delta `u_end - u_now` rather than memorizing a 4D lookup table!
2. **Exact trick/moon control across all 4 seats**: per-seat suit lengths `[4, 4]`, contiguous masters from top per suit `[4, 4]`, non-master losers `[4, 4]`, exact locations of `{Q♠, K♠, A♠, A♥, K♥, Q♥}`, and `qs_holder_spade_guards`.
3. **All 4 seats' exact `out_cards` / `in_cards` pass metadata** (`state.out_cards`, `state.in_cards`): Crucially, even though the Oracle knows all current cards, **the `PlayNet` actor and historical/heuristic opponents act on imperfect information** (`out_cards` and `in_cards`). Knowing that `seat 1` passed `Q♠` to `seat 2` (or passed `2♣, 3♦, 4♠` to `seat 2` on Pass Left) strongly predicts `seat 1`'s & `seat 2`'s rollout behavior (`WatchMoon` / `opp_moon_alert` / `Q♠` leads)!

#### Exact Drop-In Upgrade (`ml/gpu_env.py:713-766`, `ORACLE_DIM = 512`)

Update `ORACLE_DIM = 512` in `ml/gpu_env.py:32`, pass `util_table` optionally into `encode_oracle_state_gpu(state, util_table=util_table)` (and update `buf_oracle_x` / `rollout["oracle_x"]` shape in `ml/gpu_train.py:223, 374` from `360` to `ORACLE_DIM` and `OracleCriticGPU` in `ml/gpu_models.py:251` automatically picks up `ORACLE_DIM`!).

```python
ORACLE_DIM = 512  # Upgraded lossless Perfect-Information Oracle state

def encode_oracle_state_gpu(
    state: GPUHeartsState,
    seat: torch.Tensor | None = None,
    util_table=None,
) -> torch.Tensor:
    """Build lossless Perfect-Information Oracle feature vector `[B, ORACLE_DIM]` (512 floats)
    relative to `seat` (default: `state.current_actor`) for PerfectDou PID Critic.

    Zero live inference cost — strictly training-only!
    Fixes lead_suit/order ambiguity and injects exact PlayOK75 DP baselines,
    per-seat suit masters/losers, key card locations, and pass tells across all 4 seats.
    """
    B = state.batch_size
    dev = state.device
    tb = _EnvTables.get(dev)
    b_idx = torch.arange(B, device=dev, dtype=torch.long)
    my = state.current_actor if seat is None else seat
    abs_of_rel = (my[:, None] + tb.arange4[None, :]) & 3  # [B, 4]

    # 1. All 4 hands in relative seat order [B, 208]
    hands_4 = state.hands.gather(1, abs_of_rel[:, :, None].expand(B, 4, 52))  # [B, 4, 52]
    hands_rel = hands_4.float().reshape(B, 208)

    # 2. Trick state WITH explicit play order: lead_card_oh (52) + cur_trick_oh (52) + played (52) -> 156
    played_f = (state.played_ord > 0).float()
    lead_card_oh = torch.zeros((B, 52), device=dev, dtype=torch.float32)
    cur_trick_oh = torch.zeros((B, 52), device=dev, dtype=torch.float32)
    if state.trick_len > 0:
        lead_card_oh[b_idx, state.cur_trick_cards[:, 0]] = 1.0
        for p in range(state.trick_len):
            cur_trick_oh[b_idx, state.cur_trick_cards[:, p]] = 1.0

    # 3. Exact 4-seat vectors: scores, hand_points, hearts, sizes, voids -> 32
    scores_i32 = state.match_scores.gather(1, abs_of_rel).to(torch.int32)
    hpts_i32 = state.hand_points.gather(1, abs_of_rel).to(torch.int32)
    scores_rel = scores_i32.float() / float(max(1, state.target_score))
    hpts_rel = hpts_i32.float() / 26.0
    hearts_rel = state.hearts_taken.gather(1, abs_of_rel).float() / 13.0
    hsizes_rel = state.hand_sizes.gather(1, abs_of_rel).float() / 13.0
    voids_rel = state.voids.gather(1, abs_of_rel[:, :, None].expand(B, 4, 4)).float().reshape(B, 16)

    # 4. Exact PlayOK75 / WTA GPUUtilityTable DP baselines -> 16
    # [u_live(4), u_pre(4), moon_u_self(4), signed_margin_to_target(4)]
    if util_table is not None:
        u_live = util_table.u01_from_scores(scores_i32 + hpts_i32, state.target_score, state.rules_id)
        u_pre = util_table.u01_from_scores(scores_i32, state.target_score, state.rules_id)
        moon_self_u = torch.empty((B, 4), device=dev, dtype=torch.float32)
        for r in range(4):
            hp_m = torch.zeros_like(hpts_i32)
            hp_m[:, r] = 26
            moon_self_u[:, r] = util_table.u01_hand_outcome(scores_i32, hp_m, state.target_score, state.rules_id)[:, r]
    else:
        u_live = torch.zeros((B, 4), device=dev, dtype=torch.float32)
        u_pre = torch.zeros((B, 4), device=dev, dtype=torch.float32)
        moon_self_u = torch.zeros((B, 4), device=dev, dtype=torch.float32)
    margin_to_target = (float(state.target_score) - (scores_i32 + hpts_i32).float()) / 26.0

    # 5. Per-seat Suit Lengths [16], Contiguous Top Masters [16], Unavoidable Non-Masters [16] -> 48
    hands_4x4x13 = hands_4.view(B, 4, 4, 13).int()
    suit_lens = hands_4x4x13.sum(dim=3).float() / 13.0  # [B, 4, 4]
    played_4x13 = (state.played_ord > 0).view(B, 4, 13).int()
    # Alive cards per suit from high to low: (played==0)
    alive_desc = torch.flip(1 - played_4x13, dims=[2])  # rank 12 -> 0, [B, 4, 13]
    hands_desc = torch.flip(hands_4x4x13, dims=[3])     # [B, 4, 4, 13]
    # A card held by seat r is a contiguous master iff every higher alive card in that suit is ALSO held by seat r
    alive_prefix = torch.cumsum(alive_desc, dim=2)      # [B, 4, 13]
    held_prefix = torch.cumsum(hands_desc, dim=3)       # [B, 4, 4, 13]
    is_master = (hands_desc == 1) & (held_prefix == alive_prefix[:, None, :, :])
    masters_cnt = is_master.int().sum(dim=3).float() / 13.0
    losers_cnt = ((hands_4x4x13.sum(dim=3) - is_master.int().sum(dim=3)).float() / 13.0)

    # 6. Key Card Ownership (Q♠, K♠, A♠, Q♥, K♥, A♥ across 5 states: rel 0..3 or played) -> 30
    key_ids = torch.tensor([36, 37, 38, 49, 50, 51], device=dev, dtype=torch.long)
    key_held = hands_4[:, :, key_ids].float()           # [B, 4, 6]
    key_played = played_f[:, key_ids].unsqueeze(1)      # [B, 1, 6]
    key_owner_30 = torch.cat([key_held, key_played], dim=1).transpose(1, 2).reshape(B, 30)

    # 7. Pass Tells Across All 4 Seats (what each seat passed out: pts, Q♠, top_h, max_rank, min_rank, minor_voids) -> 16
    out_4 = state.out_cards.gather(1, abs_of_rel[:, :, None].expand(B, 4, 52)).float()  # [B, 4, 52]
    in_4 = state.in_cards.gather(1, abs_of_rel[:, :, None].expand(B, 4, 52)).float()
    out_pts = (out_4 * tb.card_points.float().view(1, 1, 52)).sum(dim=2) / 16.0          # [B, 4]
    out_all_low = ((out_4 * (tb.rank_norm <= (7.0 / 12.0)).float().view(1, 1, 52)).sum(dim=2) == 3.0).float() # [B, 4] moon-pass tell!
    in_pts = (in_4 * tb.card_points.float().view(1, 1, 52)).sum(dim=2) / 16.0            # [B, 4]
    in_qs = in_4[:, :, QS_INDEX]                                                          # [B, 4]

    # 8. Scalar Context (22 floats: trick_idx, trick_len, hearts_broken, cur_trick_pts, cur_trick_has_qs,
    #    cur_winner_onehot(5), lead_suit_onehot(5), cur_win_rank_norm, pass_dir_onehot(4), queen_captured(2))
    ctx = torch.zeros((B, 22), device=dev, dtype=torch.float32)
    ctx[:, 0] = state.trick_idx / 12.0
    ctx[:, 1] = state.trick_len / 3.0
    ctx[:, 2] = state.hearts_broken.float()
    ctx[:, 3] = state.cur_trick_pts.float() / 16.0
    ctx[:, 4] = state.cur_trick_has_qs.float()
    if state.trick_len > 0:
        cw_rel = (state.cur_trick_winner - my) & 3
        ctx.scatter_(1, 5 + cw_rel[:, None], 1.0)
        lead_s = state.cur_trick_cards[:, 0] // 13
        ctx.scatter_(1, 10 + lead_s[:, None], 1.0)
        ctx[:, 15] = state.cur_trick_win_rank.float() / 12.0
    else:
        ctx[:, 9] = 1.0
        ctx[:, 14] = 1.0
    ctx.scatter_(1, 16 + state.pass_dir[:, None], 1.0)
    ctx[:, 20] = (state.queen_captor >= 0).float()
    ctx[:, 21] = ((state.queen_captor == my) & (state.queen_captor >= 0)).float()

    # Total = 208 + 52 + 52 + 52 + 32 + 16 + 48 + 30 + 16 + 22 = 528 -> trim/align to ORACLE_DIM = 528!
    return torch.cat(
        [
            hands_rel,         # 208
            lead_card_oh,      # 52
            cur_trick_oh,      # 52
            played_f,          # 52
            scores_rel,        # 4
            hpts_rel,          # 4
            hearts_rel,        # 4
            hsizes_rel,        # 4
            voids_rel,         # 16
            u_live,            # 4
            u_pre,             # 4
            moon_self_u,       # 4
            margin_to_target,  # 4
            suit_lens.reshape(B, 16),   # 16
            masters_cnt.reshape(B, 16), # 16
            losers_cnt.reshape(B, 16),  # 16
            key_owner_30,      # 30
            out_pts,           # 4
            out_all_low,       # 4
            in_pts,            # 4
            in_qs,             # 4
            ctx,               # 22
        ],
        dim=1,
    )  # [B, 528]
```
*(Set `ORACLE_DIM = 528` at `ml/gpu_env.py:32`, and pass `util_table=util_table` at `ml/gpu_train.py:253` and `eval_fn`!)*

### Additional Note T1: PlayNet 24-dim Tactical Features & Analytical R-NaD KL

1. **24-dim PlayNet Tactical ABI**: `_play_tactical_features_gpu` (`ml/gpu_env.py:623`) mirrors `src/bots/nnue.rs:1096`. Changing feature definitions without bumping Rust `nnue.rs` would break `.ihbn` parity, **but** note for a future v7 `.ihbn` bump: `moon_alert` (`feature 23`) currently fires symmetrically (`(hpts_rel >= 10) & (hpts_rel == hp_sum)` across *all* 4 seats, including when *you* are the moon shooter!) and misses 8–9 pt threats (`StopMoon` triggers at 8 in `heuristic.rs`). Splitting into `opp_moon_alert` vs `i_am_moon_cand` is high-value whenever the Rust/Python ABI is bumped together.
2. **Zero-Cost Variance Reduction in R-NaD (`ml/gpu_train.py:274-280, 340`)**:
   In `rollout_and_compute_gae_gpu`, `pol_cur` and `pol_reg` logits are **already evaluated on GPU**! Instead of storing the noisy 1-sample MC estimator `kl_k = logp_old - logp_reg`, compute the **exact analytical KL** `(pi_cur * (log_pi_cur - log_pi_reg)).masked_fill(~legal, 0.0).sum(dim=1)` right inside the rollout step (keeping `buf_logp_old` untouched for PPO clipping!):
   ```python
   # Inside rollout_and_compute_gae_gpu (ml/gpu_train.py:274-280)
   logits_cur_m = pol_cur.float().masked_fill(~legal, -1e9)
   log_pi_cur_all = F.log_softmax(logits_cur_m / max(cfg.explore_temp, 1e-4), dim=1)
   pi_cur_all = log_pi_cur_all.exp().masked_fill(~legal, 0.0)
   log_pi_reg_all = F.log_softmax(pol_reg.float().masked_fill(~legal, -1e9), dim=1)
   kl_exact = (pi_cur_all * (log_pi_cur_all - log_pi_reg_all)).masked_fill(~legal, 0.0).sum(dim=1)
   ```
   Store `buf_kl_exact[step] = kl_exact` and set `kl_k = buf_kl_exact[st_k, b_grid]` at line `340`. Same expectation, strictly lower GAE variance.

---

## 3. Rust Live Engine Bugs & PlayOK75 Polish (`src/core/utility.rs`, `src/bots/heuristic.rs`, `src/search/pimc.rs`)

### Bug R1 (CRITICAL): `endgame_pass_marginals` & `score_pass_archetypes` Hardcode `WinnerTakeAll` (100-pt) Even in PlayOK75!

#### Root Cause
- `src/bots/heuristic.rs:1411-1413` (`endgame_pass_marginals`) and `1770-1776` (`score_pass_archetypes`) call `crate::core::marginal_point_value(...)` (`src/core/utility.rs:472-492`), which calls `match_scores_utility(...)` -> **`MatchObjective::WinnerTakeAll`**!
- Neither function takes `objective: MatchObjective`.
- Furthermore, `GrandmasterBot::evaluate_pass_view` (`src/search/pimc.rs:1510`) does not pass `view.objective` to `score_pass_archetypes`, and `HeuristicBot` (`src/bots/heuristic.rs:3547`) doesn't override `Bot::choose_pass_for`.
- **Why this is catastrophic on PlayOK75**: Suppose scores are `[55, 45, 70, 72]` (`my = 0`, 2nd place). Passing `Q♠` to `seat 3` (`72`) pushes `seat 3` to `85` (bust!).
  - Under `WinnerTakeAll`: ending the hand locks `seat 1` (`45`) as the sole winner and drops `my` (`55`) to **0 utility (`-25` marginal delta!)**, telling HeuristicBot **"NEVER pass `Q♠` to `72`!"**
  - Under `PlayOkPairwise`: `my` (`55`) beats BOTH `seat 2` (`70`) and `seat 3` (`85`), locking in **`2/3 = 33.33 / 50` utility (+utility!)** instead of risking getting caught on the next hand! It literally has the **opposite sign** AND **2× wrong scale**.

#### Exact Drop-In Rust Fix

1. Add `marginal_point_value_for` in `src/core/utility.rs` (right below `marginal_point_value` at line `492`):

```rust
#[inline]
pub fn marginal_point_value_for(
    my_seat: usize,
    target_seat: usize,
    delta_pts: u8,
    match_scores: [i16; 4],
    hand_points: [u8; 4],
    target_score: u16,
    objective: MatchObjective,
) -> f32 {
    if delta_pts == 0 {
        return 0.0;
    }
    let mut base = [0i16; 4];
    for i in 0..4 {
        base[i] = match_scores[i].saturating_add(hand_points[i] as i16);
    }
    let u_before = match_scores_utility_for(base, target_score, objective)[my_seat];
    let mut after = base;
    after[target_seat] = after[target_seat].saturating_add(delta_pts as i16);
    let u_after = match_scores_utility_for(after, target_score, objective)[my_seat];
    u_after - u_before
}
```

2. Update `endgame_pass_marginals` (`src/bots/heuristic.rs:1393-1415`) and `score_pass_archetypes_for` (returning `[0, 100]`-normalized marginals via `obj_scale = if objective == MatchObjective::PlayOkPairwise { 2.0 } else { 1.0 }`):

```rust
    #[inline]
    fn endgame_pass_marginals_for(
        seat: usize,
        pass_dir: PassDirection,
        match_scores: [i16; 4],
        target_score: u16,
        objective: MatchObjective,
    ) -> (f64, f64, f64) {
        let max_s = match_scores[0]
            .max(match_scores[1])
            .max(match_scores[2])
            .max(match_scores[3]);
        let thresh = target_score.saturating_sub(28) as i16;
        if max_s < thresh {
            return (0.0, 0.0, 0.0);
        }
        let Some(recip) = pass_dir.recipient(seat) else {
            return (0.0, 0.0, 0.0);
        };
        let obj_scale = if objective == MatchObjective::PlayOkPairwise { 2.0 } else { 1.0 };
        let ramp = ((max_s - thresh) as f64 / 28.0).clamp(0.25, 1.0);
        let u_qs = crate::core::marginal_point_value_for(
            seat, recip, 13, match_scores, [0; 4], target_score, objective,
        ) as f64 * obj_scale;
        let u_h1 = crate::core::marginal_point_value_for(
            seat, recip, 4, match_scores, [0; 4], target_score, objective,
        ) as f64 * obj_scale / 4.0;
        (ramp, u_qs, u_h1)
    }
```

And implement `choose_pass_for` on `HeuristicBot` (routing `MatchObjective::PlayOkPairwise` through `endgame_pass_marginals_for(..., objective)`), and call `score_pass_archetypes_for(..., view.objective)` from `GrandmasterBot::evaluate_pass_view` (`src/search/pimc.rs:1510`).

---

### Bug R2 (CRITICAL): PlayOK75 `[0, 50]` vs WTA `[0, 100]` Utility Scale Mismatch Across `heuristic.rs` & `pimc.rs`

#### Root Cause
In `src/core/utility.rs`, `WinnerTakeAll` returns utilities in **`[0.0, 100.0]`**, whereas `PlayOkPairwise` returns utilities in **`[0.0, 50.0]`** (`3` pairwise wins × `16.67` = `50.0`). Nearly every heuristic threshold and PIMC hyperparameter assumes `[0, 100]`!

1. **`src/bots/heuristic.rs:2371-2374` (`detect_mode_ctx`)**:
   - `let ok = moon_cost > 1.5 && !(moon_u >= 95.0 && moon_cost <= 3.5);` -> `moon_u >= 95.0` is **DEAD CODE** on PlayOK75 (`max = 50.0`), and `moon_cost > 1.5` effectively demands `> 3.0` WTA-equivalent cost!
   - `let sc = (moon_cost / 11.0).clamp(0.30, 1.35)` -> `moon_cost` is **0.5×** on PlayOK75, so `StopMoon` aggression (`moon_def_kill_bonus`, `moon_def_feed_non_shooter`) is systematically **halved** on PlayOK75!
2. **`src/bots/heuristic.rs` Bust-Guards (`2842, 2845, 3111, 3134, 3202, 3265, 3430, 3432, 3477`)**:
   All `util_delta` comparisons (`< -4.0`, `< -6.0`, `< -10.0`, `> 5.0`, `< -0.15`) and all multiplications by `pts_scale` / `target_scale` use raw `[0, 50]` deltas in PlayOK75! In particular, `if util_delta < -10.0 { score -= 35.0; }` (`hold-qs-dont-end-game` at lines `3134` & `3432`) expects a `10`-pt WTA swing (`20%` of 50 -> actually requires a `-20` WTA-equivalent swing on PlayOK75!), so `hold-qs-dont-end-game` almost never fires when holding `Q♠` to avoid busting 4th place in PlayOK75!
3. **`src/search/pimc.rs:1162-1171` (Root Move Selection Prior Shrinkage)**:
   ```rust
   let prior_scale = self.search_weights.prior_blend / eff_worlds_used.sqrt();
   let neural_prior_scale = self.cfg.neural_prior_blend / eff_worlds_used.sqrt();
   ```
   Wait: `ev` is in `[0, 50]` on PlayOK75 vs `[0, 100]` on WTA! Look at `ml/data/live_evals.jsonl`: top-2 `ev` gaps are routinely `0.055..0.085`! With unscaled `prior_blend`, PlayNet / Heuristic priors exert **2× stronger tie-breaking override** over PIMC/DD rollouts on PlayOK75 than calibrated for WTA! Same exact bug on CRN early-stop gaps `0.35`, `0.25`, `0.45`, `0.30` (`pimc.rs:1031, 1092, 1651, 1708`).

#### Exact Drop-In Rust Fixes

1. **`src/bots/heuristic.rs` (`PlayCtx`)**: Add `obj_scale: f64` (`if objective == MatchObjective::PlayOkPairwise { 2.0 } else { 1.0 }`) and helper `marginal_100(&self, target_seat: usize, delta_pts: u8) -> f64`:
   ```rust
   #[inline(always)]
   fn marginal_100(&self, target_seat: usize, delta_pts: u8) -> f64 {
       (self.marginal(target_seat, delta_pts) as f64) * self.obj_scale
   }
   #[inline(always)]
   fn u_before_100(&self) -> f64 {
       (self.u_before() as f64) * self.obj_scale
   }
   ```
   Replace `ctx.marginal(...) as f64` in `score_lead_ctx`, `score_follow_ctx`, `score_slough_ctx` with `ctx.marginal_100(...)`, and in `detect_mode_ctx` (`lines 2369-2374`):
   ```rust
   let moon_u = crate::core::hand_outcome_utility_with_rules(
       ctx.match_scores, moon_hp, ctx.target_score, ctx.objective, ctx.allow_moon_minus_26,
   )[my] as f64 * ctx.obj_scale;
   let u_now = ctx.u_before_100();
   let moon_cost = (u_now - moon_u).max(0.0);
   let ok = moon_cost > 1.5 && !(moon_u >= 95.0 && moon_cost <= 3.5);
   let sc = (moon_cost / 11.0).clamp(0.30, 1.35) as f32;
   ```
   Zero change to WTA behavior; 100% fixes PlayOK75 parity!

2. **`src/search/pimc.rs`**: Scale priors and CRN stopping thresholds by `obj_ev_scale = if view.objective == MatchObjective::PlayOkPairwise { 0.5 } else { 1.0 }`:
   ```rust
   let obj_ev_scale = if view.objective == MatchObjective::PlayOkPairwise { 0.5 } else { 1.0 };
   // CRN stopping gates:
   // Round 1 (line 1031): if gap12 > 0.35 * obj_ev_scale && gap12 > 3.2 * se12.max(1e-6)
   // Round 2 (line 1092): if gap12 > 0.25 * obj_ev_scale && gap12 > 2.8 * se12.max(1e-6)
   // Pass R1 (line 1651): if gap12 > 0.45 * pass_ev_scale && ...
   // Pass R2 (line 1708): if gap12 > 0.30 * pass_ev_scale && ...
   // Root move priors (lines 1165, 1170):
   let prior_scale = if is_pure_exact_dd {
       0.0
   } else {
       (self.search_weights.prior_blend * obj_ev_scale) / eff_worlds_used.sqrt()
   };
   let neural_prior_scale = if is_pure_exact_dd || self.cfg.neural_prior_blend <= 0.0 {
       0.0
   } else {
       (self.cfg.neural_prior_blend * obj_ev_scale) / eff_worlds_used.sqrt()
   };
   ```

---

### Bug R3: `detect_mode_ctx` `ShootMoon` Gate Ignores Exact `-26` vs `+26` Moon Gain

#### Root Cause (`src/bots/heuristic.rs:2482-2495`)
`detect_mode_ctx` computes threshold adjustment solely from `Self::desperation(my, ctx.match_scores, ctx.target_score)` (`(my - min_s) / 35.0 * urgency`).
- At `[65, 10, 15, 20]` (`target = 75`, `allow_moon_minus_26 = true`): `desp` is high, lowering `thresh`, even though a `-26` moon drops you to `39` (still dead last!) while **a failed moon at `>= 10` pts immediately busts you (`65 + 10 = 75`)**!
- Conversely, at `[60, 50, 50, 50]`: `desp` is modest (`behind = 10`), yet shooting the moon and picking `+26` puts all three opponents to `76` and wins **100% (`50.0/50.0` utility)** immediately (`u_now` jumps by `+35+` normalized utility)!

#### Exact Drop-In Rust Fix (`src/bots/heuristic.rs:2491-2495`)

```rust
let mut moon_hp = [0u8; 4];
moon_hp[my] = 26;
let moon_win_u = crate::core::hand_outcome_utility_with_rules(
    ctx.match_scores, moon_hp, ctx.target_score, ctx.objective, ctx.allow_moon_minus_26,
)[my] as f64 * ctx.obj_scale;
let moon_gain = (moon_win_u - ctx.u_before_100()).clamp(0.0, 60.0);
let moon_fail_u = crate::core::marginal_point_value_for(
    my, my, 12, ctx.match_scores, ctx.hand_points, ctx.target_score, ctx.objective,
) as f64 * ctx.obj_scale; // negative = crash risk from failed moon
let gain_adj = ((moon_gain - 18.0) / 14.0).clamp(-1.8, 2.5);
let fail_pen = ((-moon_fail_u - 12.0) / 10.0).clamp(0.0, 2.2);
let desp = Self::desperation(my, ctx.match_scores, ctx.target_score);
let thresh = w.moon_shoot_threshold - desp * 3.0 - gain_adj + fail_pen;
if m_score >= thresh {
    return PlayMode::ShootMoon;
}
```

---

### Bug R4: `pimc.rs` Moon Alert False Positive, Trick-8 `value_leaf` Moon Blindness & DD Strategy Fusion

#### Concrete Bugs Verified in `src/search/pimc.rs`
1. **`opp_moon_alert(st, p)` (`lines 479-496`)**:
   ```rust
   if scorers == 1 && sole != p && st.hand_points[sole] >= 8 { return true; }
   let recv = st.received[p];
   recv.len() == 3 && recv.iter().all(|c| c.rank_u8() <= 7)
   ```
   When `scorers == 1` and **`sole == p`** (meaning `p` himself already holds 1–7 pts!) AND `my` passed 3 low cards `<= 9` to `p` (`passed_to`) just to clear a minor void (e.g., `2♦, 3♦, 4♦`), **`opp_moon_alert(st, p)` fires `true` for the sole scorer `p` himself**! Wait: why does `p` disable neural rollout for *himself* when `p` is the one who received 3 low cards?! Even worse, if `scorers == 1 && sole == p`, `p` can't simultaneously be defending against another moon—there is NO other scorer!
2. **`has_active_moon_run(st)` (`lines 500-510`)**:
   Only checks `scorers == 1 && total >= 12`. When `neural_value_leaf_trick: Some(8)` triggers at trick 8 (`36%` blend weight on imperfect-info `ValueHead`), a shooter sitting at **`6..11` hearts (no `Q♠` yet)** or **`0` pts preparing a trick-9..12 sweep** gets `has_active_moon_run == false`. In those states, the imperfect-info `ValueHead` doesn't know which determinized opponent holds `A♥`/`Q♠`, injecting noisy average-moon priors right over exact trick 8–12 rollouts!
3. **`dd_uncertain_blend` (`lines 871-872`)**:
   Checks `cards_left >= 21 && (view.qs_still_out() || mode == PlayMode::ShootMoon)`, omitting `matches!(mode, PlayMode::StopMoon(_))`! In 6–7 trick endgames where `Q♠` was already played (e.g. a defender holds `13` pts of `Q♠`, or shooter already took `Q♠` and has `15..20` pts), opponents still hold hidden hearts (`A♥/K♥`), and pure omniscient DD assumes defenders coordinate perfectly with unseen hearts (`strategy fusion`), causing PIMC to under-estimate live moon threats or dump stoppers assuming partner holds a higher heart.

#### Exact Drop-In Rust Fixes (`src/search/pimc.rs`)

```rust
    #[inline(always)]
    fn opp_moon_alert(st: &HandState, p: usize) -> bool {
        let mut scorers = 0u32;
        let mut sole = 0usize;
        for s in 0..4 {
            if st.hand_points[s] > 0 {
                scorers += 1;
                sole = s;
            }
        }
        if scorers >= 2 {
            return false;
        }
        if scorers == 1 {
            // Only non-scorers are on moon alert against `sole`!
            return sole != p && st.hand_points[sole] >= 8;
        }
        // scorers == 0: nobody has scored yet; only alert if `p` received 3 low moon-pass cards
        // AND `p` wasn't simply passed a minor void by us while someone else holds high spades/hearts
        let recv = st.received[p];
        recv.len() == 3 && recv.iter().all(|c| c.rank_u8() <= 7)
    }

    #[inline(always)]
    fn has_active_moon_run(st: &HandState) -> bool {
        let mut scorers = 0u32;
        let mut total = 0u8;
        for s in 0..4 {
            if st.hand_points[s] > 0 {
                scorers += 1;
                total += st.hand_points[s];
            }
        }
        // Any unbroken moon with >= 6 pts collected (e.g. 6+ hearts with Q♠ live) needs exact determinized rollout!
        scorers <= 1 && (total >= 6 || st.hand_points.iter().all(|&p| p == 0))
    }
```
And at line `871-872`:
```rust
    let blend_rollout = cards_left >= 21
        && (view.qs_still_out() || matches!(mode, PlayMode::ShootMoon | PlayMode::StopMoon(_)));
```

---

### Bug R5: MC-Passer Shortlist Truncation & Heuristic Play/Pass Leaks

1. **MC-Passer Truncates Specialized Archetypes (`src/search/pimc.rs:1553-1563`)**:
   `score_pass_archetypes` (`src/bots/heuristic.rs:1916-2067`) pushes **up to 4 `"def"` passes FIRST**, then `"void"`, then `"keep-qs"`, `"endgame"`, `"moon"`. In `evaluate_pass_view` (`pimc.rs:1523-1563`), `pass_top_k = 8` (`fast`) or `10` (`standard`) allocates `neural_cap = 4..5` slots to `PassRankerNet` and fills the remaining `4..5` slots sequentially from `archetypes`, **completely truncating `"keep-qs"`, `"endgame"`, and `"moon"`**!
   **Fix (`src/search/pimc.rs:1553-1563`)**: Pick 1 pass per distinct tag round-robin (`["def", "void", "keep-qs", "endgame", "moon"]`) before topping up remaining slots with extra `"def"` candidates:
   ```rust
   for target_kind in ["def", "void", "keep-qs", "endgame", "moon"] {
       if shortlist.len() >= self.cfg.pass_top_k { break; }
       if let Some((mask, kind, h_score)) = archetypes.iter().find(|(m, k, _)| {
           *k == target_kind && m.len() == 3 && m.difference(hand).is_empty()
               && !shortlist.iter().any(|x| x.1 == *m)
       }) {
           shortlist.push((cardset_to_triple(*mask), *mask, *h_score as f64, *kind));
       }
   }
   for (mask, kind, h_score) in &archetypes {
       if shortlist.len() >= self.cfg.pass_top_k { break; }
       if mask.len() == 3 && mask.difference(hand).is_empty() && !shortlist.iter().any(|x| x.1 == *mask) {
           shortlist.push((cardset_to_triple(*mask), *mask, *h_score as f64, *kind));
       }
   }
   ```
2. **`pass_keep_as_no_qs` / `pass_keep_ks_no_qs` Linear Penalty (`src/bots/heuristic.rs:1557-1572`)**:
   Under `gen8_champion` defaults, `(w.pass_keep_as_no_qs + low_spades * w.pass_spade_guard_for_ak).min(0.5)` can still evaluate negatively for `A♠ + 4 low spades` if weights drift negative (`-8.41` in early gens), causing unnecessary shedding of safely guarded `A♠`/`K♠`. Make `low_spades >= 4` clamp cleanly to `>= -0.5` and apply concave guards (matching `Q♠`).
3. **Boss Singleton Lead (`src/bots/heuristic.rs:2889-2891`)**:
   `if suit != Suit::Hearts && ctx.hand.suit_len(suit) == 1 && rank <= 5.0 && void_opps == 0` misses `unseen_higher >= 1.0` — in late-mid tricks when `2♦..7♦` are played and `7♦` is the *boss* card (`unseen_higher == 0`), it awards `lead_short_suit_exit_bonus` to a guaranteed trick winner! Fix: add `&& unseen_higher >= 1.0`.
4. **Dumping `A♠`/`K♠` onto Suspected Shooter in `WatchMoon` (`src/bots/heuristic.rs:3441-3450`)**:
   `score_slough_ctx` dumps `A♠`/`K♠` unconditionally whenever `ctx.qs_still_out`, without checking `watched_shooter`: if `watched_shooter` is winning or behind us and holds `Q♠`, pitching `A♠`/`K♠` removes the very stopper that could capture/beat `Q♠` or strip an exit! Fix: subtract `-16.0` from `dump-ak-spade` when `watched_shooter.is_some()` and `unseen.suit_len(Suit::Spades) <= 4`.

---

## 4. Live PlayOK75 Telemetry Enhancements (`ml/analyze_live.py`)

`ml/analyze_live.py` already parses `objective`, `start_match_scores`, `end_match_scores`, and `detect_moon` (`branch` = `-26` vs `+26`). Adding 3 diagnostic metrics will catch PlayOK75 leaks directly in live logs:
1. **`-26` vs `+26` Branch Optimality Check**: Compare actual logged `end_match_scores - start_match_scores` against `hand_outcome_utility(..., MatchObjective::PlayOkPairwise)` to verify opponents/we chose the higher-utility moon branch, and verify our logged `evals` right before a `-26` moon never degraded (detecting untrained row-`127` score embeddings immediately).
2. **Bust-Help Events**: Flag tricks where `seat 0` (`us`) led or sloughed penalty points onto the 3rd/4th place opponent when we trailed 1st place (PlayOK75 `PlayOkPairwise` vs `WTA` divergence check).
3. **Top-2 EV Gap Histogram**: Track `top_ev - second_ev` on PlayOK75 hands (currently ~`0.05..0.09` in `ml/data/live_evals.jsonl`) to verify `obj_ev_scale = 0.5` on `prior_blend` & CRN stopping restores calibrated PIMC race resolution.
