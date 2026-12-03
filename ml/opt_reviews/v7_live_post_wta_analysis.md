# IronHeart v7 on rated PlayOK · December 3, 2026

**Latest recorded rating: 1247.** The v7 file begins at 1207, reaches 1189 and ends at 1247. The three matches that ended in that file produced one outright win, one shared first and one second. The second-place match began in the previous file. The last table was still open. The preceding WTA window fell from 1295 to 1207 and produced one win, two thirds and two fourths in the five matches with terminal boards. The records support the latency improvement. Eight observed WTA finishes are too few to estimate a deployment’s playing-strength Elo.

The largest repeated loss class across both WTA files was **taking Q♠ on an ordinary hand**: 18 captures in 72 non-moon deals, costing a total of 147.5 percentage points of modeled board equity across separate positions. Seven opponent moons cost another 86.2 points. These are realized score swings, including luck and opponents’ decisions. The largest single loss came from taking **one heart** at a tied lead.

## What ran, when, and what the counts mean

All times are UTC on December 3. **A** means one-based physical line in `logs/live_v7/earlier_today/live_hands.jsonl`; **B** means the same in `logs/live_v7/live_hands.jsonl`. **EA** and **EB** denote the corresponding native eval files. A line identifies a hand even when table IDs or hand serials repeat. Boards and tricks rotate to hero = S0, left = S1, across = S2, right = S3. The v7 field `my_seat` is the absolute lobby seat. For example hero won B19 on 51, not on the 97 in absolute-seat index 2. See `extension/playok_bridge.js`, construction of `matchScores`.

| Working cohort | Hand rows and observed time | Evidence and boundary conditions |
|---|---|---|
| Overnight promoted v6 | A127–479 · 09:41:37–15:56:56 | First hand after the 09:40:04 promotion commit. All pairwise. A1–126 predate this proxy. The original 479-hand and 4,586-eval archives are exact byte prefixes of A and EA. |
| Full promoted pairwise v6 | A127–507 · through 16:34:17 | Adds **28 pairwise rows** to the overnight cohort. Only 59 of the 87 appended A rows say WTA. The final six pairwise plays continue in EA4878–4883 after the last pairwise hand row flushed. |
| Post-WTA | A508–566 · 16:35:00–18:57:03 | First persistent WTA play at EA4884. EA4876–4877 are isolated WTA requests before six more pairwise plays. A508–510 cover a cutover in a running match. A511–566 begin after the 17:24:07 pass-fix commit, first recorded at 17:28:03. Later changes include the 17:55 Wave 1 commit. No per-request SHA distinguishes binaries within this window. |
| Live v7 file | B1–29 · 18:57:03–19:42:51 | File opens in the same table epoch and at exactly A566’s end time, also the commit minute of `c27e89d`. B1 still has server calls in EA; current EB traffic starts at EB10, 18:58:37, during B2. The first persisted new extension schema (`my_seat`, `table_epoch`, site mask) appears at B14, 19:17:52. Thus B1–29 is a deployment-window label, not proof of 29 deals played end-to-end by the new stack. |

The four snapshot SHA-256 prefixes in A / EA / B / EB order are `df88071a9997c00c`, `e641df76b6304f6e`, `2bd279abb3372e71`, `82fe903e9e731e11`. Repository HEAD was `c27e89d`. No live-table queries or changes were required.

## Scorecard

| Metric | Overnight v6 | Full pairwise v6, including overnight | Post-WTA | Live v7 file |
|---|---:|---:|---:|---:|
| Recorded rating, first → last | 1192 → 1222 | 1192 → 1295 | 1295 → 1207 | 1207 → 1247 |
| Observed rating points per wall-clock hour | +4.8 | +15.0 | −37.2 | +52.4 |
| Terminal boards | 26 | 28 | 5 | 3 |
| Outright 1st / shared 1st / 2nd / 3rd / 4th | 7 / 0 / 9 / 6 / 4 | 8 / 0 / 10 / 6 / 4 | 1 / 0 / 0 / 2 / 2 | 1 / 1 / 1 / 0 / 0 |
| Outright win rate | 26.9% | 28.6% | 20.0% | 33.3% |
| Share of matches with at least joint first | 26.9% | 28.6% | 20.0% | 66.7% |
| Scored deals / recorder rows | 251 / 353 | 272 / 381 | 55 / 59 | 29 / 29 |
| Raw penalties taken / scored deal | 1487 / 251 = 5.92 | 1599 / 272 = 5.88 | 424 / 55 = 7.71 | 199 / 29 = 6.86 |
| Actual hero scoreboard change / deal, incl. moon choice | +5.92 | +5.59 | +8.18 | +5.07 |
| Q♠ takes on strictly non-moon deals | 52 / 220 = 23.6% | 55 / 237 = 23.2% | 15 / 48 = 31.3% | 3 / 24 = 12.5% |
| Own moons / conceded moons | 10 / 21 | 12 / 23 | 2 / 5 | 3 / 2 |
| Conceded moons / scored deals | 8.4% | 8.5% | 9.1% | 6.9% |

**Rating attribution.** These rates use the first hand’s start and last hand’s end in each column. Ratings often update on the *next* table or match. For example A479 still reads 1222 after a first-place finish; A480 reads 1274. The full v6 run peaked at 1330. The post-WTA trajectory is 1295 → 1233 → 1269 → 1253 → 1238 → 1229 → 1207. The first 62-point drop spans an unresolved table and a 52-minute hole in hand recording. From the first complete post-fix match, A511, the change was 1233 → 1207, or −17.5/hour. In B the successive readings were 1207 → 1189 → 1211 → 1247. The last recorded board is 52/96/77/87 at a 100-point table. EB380–386 show the following hand underway through 19:43:52. Its finish and any later rating are unknown.

**Accounting.** Count a normal finish only with a terminal outcome and a board at target. Rank by number of lower scores, keeping a shared minimum separate. Three incomplete/negative-outcome baseline tables (A257, A331, A428) lack normal final ranks. Count each legal score transition once. Ordinary deltas sum to 26; +26 to the other three or −26 to one seat identifies a moon. For unchanged 13-trick flushes, use the next same-table, same-rating starting board with a legal settlement. A515, for example, has all 26 on S2 and the next board is 54/61/54/65. Raw points credit the shooter with 26. The Q♠ trick is actually present in **every scored deal** in these cohorts. If the denominator is all scored deals instead of strictly non-moon deals, ordinary Q♠ takes are 15/55 and 3/29 in A-post and B. Public histories include 38/55 and 22/29 full 13-trick records respectively. Short histories can still have authoritative settled scores. All 672 and 359 recorded public hero plays in A-post and B respectively match an executed-card decision at the same prefix. No duplicate played cards or broken winner-to-next-leader links were found inside those scored histories.

**Stricter v7 extension boundary.** B14–29 contain 16 scored deals, 144 raw hero penalties (9.00/deal), three own moons, one concession and two ordinary queen takes in 12 non-moon deals. B19 is the sole finish in these rows and its match started at B10 on the old recorder schema. The only match seen starting under the new schema is B20–29, still open. A win rate for matches played entirely on the visibly upgraded extension cannot yet be estimated.

## Search, transport and recorder health

| Metric | Overnight v6 | Full pairwise v6 | Post-WTA | Live v7 file |
|---|---:|---:|---:|---:|
| Top play reason explicitly reporting 0w / logged plays | 73 / 3188 (2.29%) | 73 / 3454 (2.11%) | 0 / 675 | 0 / 360 |
| Affected play-bearing recorder rows | 18 / 254 | 18 / 275 | 0 / 58 | 0 / 29 |
| Clues lost / confirmed exchanges, scored deals | 98 / 201 (48.8%) | 104 / 218 (47.7%) | 2 / 45 (4.4%) | 0 / 22 with recorded pass; 1 / 23 incl. EB-confirmed restart |
| Recorded decisions: native / WASM / bridge-only | 3390 / 1 / 0 | 3674 / 1 / 0 | 720 / 0 / 0 | 371 / 1 / 10 |
| Hand error-array entries / failed play or pass decisions | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |
| Native eval failures, objective-filtered | 20 moon-choice requests | 25 moon-choice requests | 0 / 750 | 0 / 377 |
| Native play ms, p50 / p95 / p99 (n) | 4 / 104 / 432 (3187) | 5 / 101 / 432 (3459) | 13 / 154 / 578 (701) | **11 / 108 / 108 (350)** |
| Native pass ms, p50 / p95 / p99 (n) | 72 / 78 / 82 (203) | 72 / 79 / 85 (221) | 75 / 86 / 206 (47) | **73 / 78 / 81 (24)** |
| Native DD-tagged ms, p50 / p95 / p99 / max (n) | 0 / 248 / 521 / 620 (1673) | 0 / 243 / 521 / 620 (1813) | 0 / 301 / 617 / 841 (355) | **0 / 108 / 108 / 108 (179)** |
| Client play ms, p50 / p95 / p99 | 12 / 119 / 440 | 12 / 117 / 440 | 18 / 160 / 583 | 14 / 111 / 114 |
| Client pass ms, p50 / p95 / p99 | 78 / 87 / 137 | 79 / 90 / 156 | 80 / 194 / 209 | 80 / 229 / 243 |

Percentiles are empirical nearest-rank, including zeros and forced plays. On current v7, even the 148 DD-tagged requests with multiple legal moves have p95/p99 = 108/108. **40/355** pre-v7 DD requests exceeded 108 ms. **0/179** current DD requests exceeded it and 28 equaled it at millisecond resolution. All 377 current native requests report the three models loaded, including three successful moon choices. `src/api.rs::production_gm` gates the budget on native WTA PlayOK GM options. This confirms the live server tail over this sample. The client recorded a 146 ms maximum timed play and a 243 ms maximum pass. Ten bridge decisions lack elapsed times. Server compute, client eval and time to acknowledged site play are different measurements.

For pairwise latency, filter both eval files by objective, production tier and time since A127; include EB2–9 in the overnight clock interval and extend the full baseline through EA4883. Exclude the misformed/nonproduction probes. For WTA use EA4884–5633 and EB10–386. EA includes B1 requests; EB includes next-hand requests beyond B29. These two sensors have different populations. As a cross-check, matching mode, score vector, trick index/length and recommendation within one second joins all 720 A-post native decisions to EA and 363 of B’s 371 native decisions to EB. The eight others are B1’s calls in EA. On the matched EB subset, the 341 plays were 9/108/108 ms, the 22 passes 73/78/81 ms and all 179 DD requests still had a maximum of 108 ms. EB1 is a **real malformed request** at 09:42:38, nine hours before this deployment; EB2–9 are old pairwise plays. Counting it as a current v7 game error or treating all 386 as current would be incorrect.

**Pass-clue audit.** For a scored deal match the executed triple and post-pass hand to the same table, rating and starting board within three preceding records and 120 seconds. Require the actual three-card set difference, or membership of the surviving reconnect hand in a verified earlier post-pass hand. Inspect direction and outgoing/incoming triples in the play record. Among complete 13-trick records, overnight was 82 wipes / 167 confirmed exchanges, full pairwise 87/180, A-post 0/33 and B 0/18. Including short histories exposes two lost clues in A: A507→A509 across the WTA cutover (right pass), A519→A521 after a socket drop (across pass). On the 54 scored deals starting after the pass-fix commit, 43/44 confirmed exchanges retained clues; the one loss is that reconnect. An additional **unsettled** pass at A510/EA4891 was across; EA4892–4895 immediately evaluated as hold, before the fix commit. These are distinct deals. A508 and A520 are fragments of A509 and A521. In B, EB175–178 establish a left pass and three left-direction plays on B14’s exact board before the recorder restarted as hold. The recommendation was JC/7D/8D; actual transfer identities are unverified. Thus the B restart loses known direction even though all 22 separately verifiable executed triples survived. Zero `pass_dir_fallback` flags across these four columns. That flag alone misses all these losses.

**Transport and execution.** B1 had one native fetch failure and a successful WASM play (9S), 1/382 = 0.26%. B14 accounts for all ten bridge-only decisions (2.62%); eight had more than one site-legal card. With the first three tricks missing, the bridge had to play from the site mask, including TC into a Q♠ dump on the second *recorded* trick. The deal cost 14 raw points. The remaining 371/382 decisions used native (97.12%). A-post has a table-unspecified `ws_error` attached to A511 and a socket close code 1006/page unload at A519. A520 requested TC but recorded 4S executed; its action context looked like the opening trick despite only 12 cards in hand. This is the one recommendation/execution disagreement in A-post and there are none in B. No completed trick in A520 establishes the opponent replies. The 196 populated v7 site masks agree with the recorded legal sets; only a subset of the archive contains this field. Older v6 had one WASM fetch fallback and A332 carried a ghost-table watchdog event from table 226. No current evidence establishes a clock forfeiture.

## Every observable WTA match finish

| End line / table / target | Final board, hero first | Place; rating to next start | Where the match turned |
|---|---|---|---|
| A510 · 202 / 100 | Last known 15/22/11/4 | Unresolved; 1295 → 1233 across gap | Started pairwise at A505. A509 was a six-trick fragment. EA4892–4895 continue into the next deal, with no later terminal board. Cannot assign the drop to a particular play, loss or number of matches. |
| A516 · 205 / 75 | 54/61/66/79 | 1st; +36 | A512 took 21; own +26 at A514, conceded S2 moon at A515. From 54/61/54/65, hero took zero and S3 crossed 75. |
| A541 · 225 / 150 | 169/129/138/110 | 4th; −16 | Seven ordinary queen captures (A521, 523, 524, 526, 529, 536, 541). The reconnect deal cost 21; the next two big takes cost 20 and 25. Hero already trailed S3 by 71 at A525’s start. S3’s 110 won; S1’s −26 moon on A533 mattered little to hero equity. |
| A548 · 203 / 75 | 69/82/66/17 | 3rd; −15 | S3 shot twice, A542 and A548. A543 trapped the received Q♠ for 22. A547’s own −26 kept hero alive at 43; the S3 moon then pushed S1 over 75. Hero cleared neither S2 nor S3. |
| A554 · 203 / 75 | 53/87/32/36 | 3rd; −9 | Hero opened A551 on zero with S2 at 3. S3 shot (+26); A552 cost hero another 16. At A554 S1 started on 72, S2 led on 29. S1 took 15 and busted while S2 took just three. |
| A563 · 208 / 75 | 98/25/51/60 | 4th; −22 | A555 took 21, A559 took 14, A560 took 17. At A563 hero was at 74 against the leader’s 25 with 0.07 modeled utility. After taking a heart on T2, only a moon could avert an ordinary losing settlement. The 24-point finish cost only 0.07 more equity. |
| B2 · 208 / 75 | 8/85/30/7 | 2nd; −18 | Began A564; B1 brought hero and S3 level at seven. B2 dumped Q♠ on S1’s AS, S1 eventually took 25, S3 took zero. One heart decided first. |
| B9 · 208 / 75 | 43/60/43/88 | Shared 1st; +22 | B6 concession was recovered at B8. Starting B9 five ahead of S2, hero took 1 on T2 and 4 on T3. S2 took zero. The table ended with outcome 9 and reset to zeros at B10. |
| B19 · 208 / 75 | 51/90/97/74 | 1st; +36 | B13 and B14 took 14 each. B15’s own −26 recovered; B18 conceded a moon. B19’s own +26 secured the win (native utility 100 vs 94.26 for −26). B14’s new table epoch did not start a new match. |
| B29 · 218 / 100 | 52/96/77/87 | In progress; 1247 | B24 took 22; own +26 on B25 moved hero into the lead. The next board appears in EB, without a settlement. |

One further loss occurs in the **newly appended pairwise** rows. A490, table 227/15, ended 24/86/22/50, second, −22 on the next rating. Starting 21/63/22/50, hero led 5S at T7 for one heart, then 5C at T8 for two. S2 took zero; S1 later took Q♠. Modeled WTA swing −54.2 pp even though pairwise was live. A504 won the other newly completed pairwise match. The other appended pairwise deals with at least a ten-point WTA drop were A493 (−15.8 pp, 19 raw points, led KD at T10 and received QS) and A481 (−13.2 pp, 14 raw points, forced 5D at T11 caught QS). A506 took 15 across the partial pre-cutover match. These belong to the pairwise cohort.

## Hand autopsies

### The seven conceded moons

**Six had intact exchanged-card clues. B6 was a hold.** In only one of those six passes did hero supply cards to the eventual shooter. None of the six included Q♠ in hero’s outgoing triple. All seven had zero logged 0w decisions.

| Line · shooter · modeled Δ | Pass, observed run and defensive decision |
|---|---|
| A515 · S2 · −11.1 pp | Sent AH/KC/AD **left to S1**. S1 discarded AH onto S2’s TD at T4. At T5 hero played TH under QH despite holding KH; at T6 hero played 6H under 9H, still holding KH. With AH already out, KH guarantees the point trick. Live at T6 scored the duck 64.13 vs 54.98. At the time S2 had five points; Q♠ arrived only at T12. |
| A533 · S1 · −0.3 | Sent 8C/6C/KD **across to S2**, voiding clubs. S1 won clubs with 5C, JC, QC, TC and later KC/9C/7C. Hero discarded 9H, 5H, 4H on T2–4. No same-trick substitution switches a penalty winner against the observed replies. S1 chose −26 on a 150-point board hero already trailed 116 to 60. |
| A542 · S3 · −14.2 | Sent QC/9C/8C left to S1. S3 already had Q♠ from T3. At T6 the prefix was 5H, 9H; hero played 6H, fourth seat played 8H. TH or KH beats the shooter’s 9H. Even if fourth seat overtakes the block, S3 cannot win this heart trick. Live ranked TH 28.22 vs 6H 33.70. |
| A548 · S3 · −6.8 | Sent 4H/TS/7S across, making a spade void. T2 pitched KH to S3’s KS. At T3 played TC on S3’s JC, allowing S2’s 7H to score. QC/KC/AC could beat JC; the incoming penalty is known only in hindsight. Then hero shed 9H on the shooter’s led QS, and S3 ran AH/QH/JH/TH/8H/5H. |
| A551 · S3 · −31.1 | Sent KC/2C/QD across to S2; recipient was not the shooter. Hero cashed AS on T3 and discarded KS on S3’s 7D at T7, while S3 still had zero penalties. Live scored KS 46.68 vs AH 43.60. S3 ran TC/JC/7C/4C, then QS. Retaining KS through the club run would cover that observed T12 queen; 9S was forced on the actual line. The early discard’s merit depends on the unknown queen and future leads. |
| B6 · S1 · −20.1 | Hold. S1 had one point when it led 8H at T7. Hero, fourth to 8H/4H/7H, ducked 6H (46.07) with QH legal (37.41). QH **unconditionally stops this moon** for four points. S2 discarded QS on S1’s 9D two tricks later. EB72 took 108 ms and returned four worlds. Blocking a future moon here is provable; preferring it ex ante when only one point had been shown is a calibration question. |
| B18 · S1 · −2.6 | Passed **AC/KC/QC to S1** (40.77 vs 39.68 for KC/AC/AH). S1 led those exact three clubs on T1–3. Hero discarded AH on the third (30.84 vs 25.31 for 6H), leaving 6H forced on S1’s QH next trick. Keeping AH gives a certain stop **if that heart lead follows**. At T9 hero discarded QS on the shooter’s 2H with 12 points already monopolized. This links a recipient-strength signal, a lost stopper and the final gift in the same deal. Hero still won this match. |

### Where Q♠ and score pressure mattered

The following ledger includes all ordinary queen takes, including captures in matches the bot went on to win. The trace lists the four cards in play order and the bot’s action. A same-suit alternative fixes the lead suit and the other three cards and asks whether another seat would take the queen. When hero leads, later players may change their replies. “Forced” means the engine logged exactly one legal move at that turn. Relative to the public record of each hand, the quoted trick numbers begin at one; A521 and B14 have missing prefixes.

| Hand line · table/serial | Raw points · Δ pp | Queen trick, in order | Hero card and available escape |
|---|---:|---|---|
| A512 · 205/2 | 21 · -21.5 | T8 · 4C 3C QS QH | 4C (led); no same-suit escape |
| A521 · 225/1 | 21 · -16.2 | T11 · 2S QS 4H TH | QS (second); forced |
| A523 · 225/3 | 20 · -9.7 | T12 · 6D 5S AH QS | 6D (led); no same-suit escape |
| A524 · 225/4 | 25 · -6.0 | T3 · AS QS TS 7S | AS (led); 8S, 9S |
| A526 · 225/6 | 21 · -3.1 | T12 · 9H QS 7H 3H | 9H (led); no same-suit escape |
| A529 · 225/9 | 16 · -0.8 | T8 · 3D 2D QS 6C | 3D (led); no same-suit escape |
| A536 · 225/16 | 16 · -1.1 | T12 · 2D 3D AH QS | 3D (second); forced |
| A541 · 225/21 | 24 · -0.3 | T6 · 2D 9D QS 8H | 9D (second); no same-suit escape |
| A543 · 203/2 | 22 · -9.4 | T12 · 4S 5S QS JS | QS (third); forced |
| A545 · 203/4 | 21 · -3.4 | T12 · 7H QS KD AC | 7H (led); no same-suit escape |
| A552 · 203/12 | 16 · -9.1 | T3 · 4C QS TC 9C | TC (third); 6C |
| A555 · 208/2 | 21 · -16.7 | T6 · 9D 7D QS 8D | 9D (led); no same-suit escape |
| A559 · 208/6 | 14 · -7.7 | T5 · 3C QS 4C KC | KC (fourth); no same-suit escape |
| A560 · 208/7 | 17 · -4.5 | T9 · TD 5D 9H QS | TD (led); 2D, 3D |
| A563 · 208/10 | 24 · -0.1 | T8 · QD QS TD QC | QD (led); 8D |
| B13 · 208/29 | 14 · -10.7 | T5 · 5S KH KS QS | KS (third); forced |
| B14 · 208/1 | 14 · -4.2 | T2 · TC QS 4C 6D | TC (led); no same-suit escape |
| B24 · 218/5 | 22 · -23.0 | T7 · KH AC 7H QS | KH (led); 3H, 6H |

**Five of 18** ordinary captures have a same-suit escape against the recorded replies. Four involved a lead before Q♠ was visible; only A552 involved a visible queen. There were 11 captures on hero’s lead and four with exactly one legal card. In A552 hero was third to 4C/QS. TC won, but 6C would lose to the actual fourth-seat 9C. That alternative gives the queen to S1, already on **68/75**. S3 led on 7 versus hero on 26. With only thirteen heart points left, S3 could finish at most 20 under ordinary scoring. An ordinary settlement with that transfer would end the match in a hero loss; a subsequent S1 moon would change the scoring branch. The apparent escape on the queen trick is poor evidence of an avoidable *match* loss.

**The biggest failed attacks took different forms.** On A524 the bot passed 4C/5S/6S, keeping all four aces and AS/9S/8S after the pass. It deliberately led AS at T3, collected QS, and had 25 points after T10. S1 caught the final 2H on 8D. S3 had started 46 points ahead of hero in a 150-point game, so the gamble had a score rationale. On B24, at 16/14/24/50, hero passed AC/TC/AD, received KH/JH/TH, and reached T7 with seven hearts. **KH was scored 81.99 in four worlds** at the deadline (EB304). S3 dumped QS; S2 still held QH and took T8 on hero’s 6H. S2 had five hearts at T7 (7H, QH, 5H, 4H, 2H) and could retain QH past both AH and KH. Hero’s all-heart holding could not force a moon against that defense. A low lead transfers the queen to S2 if the observed replies repeat. This was the largest ordinary v7 queen loss, −23.0 pp.

**Passing to create a void needs a trade-off test.** On A555 the bot passed one card from each of three suits, retained a singleton 5S and three side suits, and received a seventh heart. A candidate that dumped both spades (9C/5S/6S) scored 35.86 vs the chosen 39.46; it would eliminate initial spades, subject to incoming cards. Hero’s lowest diamond, 9D, caught QS over 7D/8D on T6. On A543 the right pass AD/JD/AS left two diamonds and two small spades before receipt; the bot received QS, later forced to play it at T12. A529 and A563 are concrete examples of passing QS and later catching it back on a diamond lead. No alternate pass preserves the original deal, and the logs provide no counterfactual match result.

**A one-point WTA loss.** B2 began 7/60/30/7. Sending AC/QC/KD left helped S1 control clubs and diamonds. Hero dumped the received QS fourth under S1’s AS at T2. At T3 the bot overtook 4S/9S/2S with KS (68.60 vs 68.53 for TS; 6S would duck). At T7 it used 2D to duck a heart. On T8, fourth to 8D/9H/TC, its two legal diamonds AD and QD both take the point. S3 remained on 7 while S1 busted. The largest live swing, −47.5 pp, was a loss of control over which of two co-leaders received a single point. No T8 play saves that point. Test the earlier entry and pass decisions at this board.

**A shared first the search models as a continuation.** B9 began 38/56/43/71; S3 needed four to bust. On T2 hero took one with AC, then led 9H and took all four on T3. Live scored 9H 69.92 vs 64.85 for 8S. Hero’s five points exactly exhausted its cushion over S2. S3 took the queen late and the table settled at 43/60/43/88. The local WTA LUT returns **49.31 live continuation utility** for this terminal board because `src/core/rules.rs::match_winner` requires a unique minimum. PlayOK recorded outcome 9, reset the board, and the next rating rose by 22. The log establishes a terminal tie and positive observed credit; it cannot establish the platform’s general rating formula.

### Ranking the realized board losses

The repository’s WTA continuation model uses `src/core/utility_table.bin` and the four unscaled score-gap axes, five-vertex interpolation, tied-rank averaging and bounded tiebreak in `src/core/utility.rs`. Numbers are hero utility after the actual settlement minus utility immediately before the deal, in percentage points. They include normal play, moon choices, opponent actions and the dealt cards. Terminal unique wins/losses receive 100/0. At B9 the table and platform resolve the tie differently, so its modeled Δ carries that specific caveat. A single-model score swing measures the damage to the board; it does not identify the best alternative move.

| Disjoint realized outcome | Post-WTA hands · ΣΔ pp | v7 hands · ΣΔ pp |
|---|---:|---:|
| Hero takes ordinary Q♠ | 15 · −109.6 | 3 · −37.9 |
| Opponent moon | 5 · −63.5 | 2 · −22.7 |
| Hero moon | 2 · +50.5 | 3 · +121.4 |
| All remaining scored deals | 33 · +120.8 | 21 · +66.2 |

All deals with at least a ten-point modeled drop, sorted within epoch:

| Hand · table/serial | Target | Start → settled | Modeled equity before → after | Δ pp |
|---|---:|---|---:|---:|
| A551 · 203/11 | 75 | 0/42/3/7 → 26/68/29/7 | 41.6 → 10.5 | -31.1 |
| A512 · 205/2 | 75 | 0/1/25/0 → 21/3/28/0 | 32.0 → 10.5 | -21.5 |
| A555 · 208/2 | 75 | 0/0/0/0 → 21/1/4/0 | 25.0 → 8.3 | -16.7 |
| A521 · 225/1 | 150 | 6/24/22/0 → 27/28/22/1 | 31.3 → 15.1 | -16.2 |
| A542 · 203/1 | 75 | 0/0/0/0 → 26/26/26/0 | 25.0 → 10.8 | -14.2 |
| A515 · 205/5 | 75 | 28/35/54/39 → 54/61/54/65 | 54.5 → 43.4 | -11.1 |
| B2 · 208/16 | 75 | 7/60/30/7 → 8/85/30/7 | 47.5 → 0.0 | -47.5 |
| B24 · 218/5 | 100 | 16/14/24/50 → 38/14/28/50 | 35.2 → 12.2 | -23.0 |
| B6 · 208/21 | 75 | 7/28/1/42 → 33/28/27/68 | 35.6 → 15.5 | -20.1 |
| B9 · 208/24 | 75 | 38/56/43/71 → 43/60/43/88 | 65.5 → 49.3 | -16.2 |
| B13 · 208/29 | 75 | 23/16/28/11 → 37/16/38/13 | 17.3 → 6.6 | -10.7 |

### Independent policy check

I replayed the twelve v7 **DD-tagged four-world** decisions, all on T7, plus selected moon/pressure decisions, through the bundled SIMD WASM binary (`8e3319423cda3bbd`) with all three bundled models loaded. Inputs used only hero’s hand, the original score, target, actual pass clues, public prefix, WTA and Q♠-breaks-hearts. WASM uses different search scheduling and can choose PIMC at these roots; this is a cross-backend policy check, not a clean native deadline ablation.

Six of the twelve T7 top cards changed in this replay (B5, B19, B20, B22, B24, B28). B19 was an actual win. On B6 the replay still ducked 6H, 45.85 vs 32.69 for QH, in 72 PIMC worlds. On B24 it still led a top heart, AH 80.33 vs KH 80.32, in 81 worlds. It also retained the live strategic choices on A515 T6 (duck), A542 T6 (duck with 7H), A548 T3 (TC), A551 T7 (shed KS), B18 T3 (shed AH) and B9 T3 (lead a high heart). B2 T3 changed from KS to 6S; both policies still took the T8 heart on the historical prefix. Small world counts merit testing, but these repeated choices also implicate the continuation/opponent model.

## Five next changes, ranked by live evidence

1. **Calibrate moon defense against human shooters, including saved stoppers.** Give training opponents examples where keeping a boss or cashing it ends a credible sweep. Pair each with benign one-point-monopoly controls, and evaluate WTA by score and visible threat. A515 and A542 had guaranteed ways to deny the shooter a heart trick, and B6 had a guaranteed fourth-seat stop. B18 exposed a multi-trick version. Track the block cost, shooter’s prior points, queen location and win utility of each response.
2. **Improve queen-dump and own-moon estimates at thin search roots while preserving the measured latency.** Log per-action support, independent-world counts and fallback estimates. Replay identical native requests with matched seeds under several budgets, then test a broad pre-screen estimate blended into under-sampled DD roots. B24 predicted ~82 on a four-world top-heart lead that a defender could break. A524 reached 25 on a failed attack. A560’s TD vs 2D was a 0.10 score preference before the dump. Compare WTA and raw queen captures separately so A552-style life-saving takes are valued correctly.
3. **Make the PlayOK terminal and opponent-targeting objective match observed finishes.** Add a PlayOK-specific terminal tied-lowest result and validate shared-win credit against more ties before fitting an Elo payoff. Test exact bust, tied-lead and one-point margins. At B9 the engine evaluates continuation after an observed terminal tie. At B2, 25 points on a busting S1 still lost to S3 by one. Track who actually needed each point, and use A563 as a control where a large raw penalty was almost equity-neutral.
4. **Score pass triples by the recipient’s coherent holdings and hero’s post-exchange exposure.** Replay direction-aware alternative passes using paired redeals and a human-calibrated pass distribution. On B18 the recipient ran all three gifted top clubs. On A555 test the double-spade void candidate, and on A529/A563 test the chance of receiving a dumped queen back. Measure recipient moon risk and WTA, including the cost of giving up a viable own moon. Only one of the six conceded moons with a pass was a direct gift to the shooter.
5. **Restore known history and pass state across same-match reconnects; instrument the join.** Persist the verified public prefix keyed to table, deal and board; reconcile with the site mask and observed cards before resuming search. Log engine/build hash, request/decision ID, pre/post boards and rating settlement. A519–521 lost an across pass and logged TC→4S. B14 lost a left pass and used ten bridge decisions, eight discretionary. Separate planned reloads and network drops before testing table-selection policy. The current archive supports fixing continuity; it does not establish that avoiding a particular opponent or table earns Elo.

These priorities rank testable interventions. Seat-rotated, paired replays and a larger prospective series of **settled rated matches** are needed for Elo effect sizes. With 23/55 post-WTA deals from one 150-point table and 0/29 v7 deals at that target, simple before/after hand means confound the deployment with table mix.
