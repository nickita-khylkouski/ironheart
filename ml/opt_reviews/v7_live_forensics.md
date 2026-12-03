# IronHeart v7 · PlayOK overnight forensics

## What the log establishes

The largest measured loss class was taking Q♠ outside a successful own moon. All 44 such complete hands lost modeled match equity, averaging **12.04 percentage points** and totaling **529.55 points of equity swing**. The 17 complete opponent moons cost 15.72 points each on average (267.17 total). These totals sum changes across different match positions. Neither number is recoverable Elo. The clearest repeatable defense decision is table 226, hand 12, line 320. With 17 penalties already on one opponent, IronHeart had the last play on a heart trick and the only card needed to stop the moon. Even with the fixed rules and its pass information restored, the WTA engine still chose the duck.

### Sampling and reconstruction

- Input was 479 hand-recorder rows and 4,586 native eval rows. The recorder reused table/hand IDs (342 distinct IDs), so references below are **one-based physical lines in `logs/live_overnight/live_hands.jsonl`**. Use UTC server/recorder times. The two SHA-256 prefixes are `b25dcf2b4df2b7a8` (hands) and `f78d5b88298ac757` (evals).
- The operational v6 boundary is the promotion commit `f4ba835` at **09:40:04 UTC on December 3**. The first qualifying row starts at 09:41:37, the last ends at 15:56:56. This is a time proxy because the logs have model-loaded booleans and no build or weight hashes. All 353 qualifying hand records name the old pairwise objective. Across the whole night there are 19 complete opponent moons, two before this boundary.
- Of those 353 rows, 99 have zero public tricks, 48 have 1–12 and 206 have all 13. For each complete hand I verified 52 distinct cards, 2C opening, the previous winner leading the next trick and suit legality for all four players. All **2,678** aligned hero plays match both the logged recommendation and the public card. The cohort includes 76 distinct opponent usernames. Account identity does not establish who was operating an account.
- I matched pre-pass to post-pass by the same table and score vector, up to three preceding rows within 120 seconds, and exactly 10 shared cards. In **167/167** recovered exchanges the three missing cards match the executed pass and the correct recipient's three eventual plays. Of these, 85 retained their clues, 82 finished in records labeled hold with no clues. Another 39 have no recovered exchange. Treat them as hold/unknown. The visible opponent pass is the one sent to us.
- Offline replays used the bundled `extension/wasm/ironheart.wasm` (`de8e896aa1b465b7`) and all three bundled models. Requests used `gm-ultra`, the original scores and target, actual public prefix and private hand, and reconstructed direction/outgoing/incoming cards where known. No unseen opponent cards entered hero search. When evaluating an opponent, its played cards reconstruct its own private hand, seat order is rotated and its unavailable pass clues are omitted. These are same-position policy comparisons. Native/server scheduling, subsequent plays and match wins were not replicated.

## The 17 complete conceded moons

Every row below was objectively pairwise-exposed. **11/17** had a verified split/wipe. **2/17** had a logged top candidate with zero worlds. The overlaps are ten wipe-only, one zero-only, one both, five neither. Exposure cannot assign causation. In the two zero-world hands, the consequences also differ materially. Seat numbers are relative to us (S0). The Q column is the trick on which Q♠ landed. The final column gives the hero's pre-deal to settled **WTA LUT** change. For lines 343 and 384 the recorder flushed with unchanged scores, so I used the next same-table board, which matched exactly one legal moon settlement.

| Line · table/hand | Shooter | Clues / zero-world tricks | Q | Decisive evidence or next decision to test | Δ WTA pp |
|---|---:|---|---:|---|---:|
| 142 · 202/9 | S3 | wipe | 13 | We sent the eventual shooter AC, KH, QS. They led JH, QH, KH, AH in their run. Fixed WTA sends the same three. Test recipient strength before gifting this package. | −25.6 |
| 192 · 221/3 | S1 | wipe | 8 | We sent AD, QC, TD left. S1 led AD, QD, JD, TD and an opponent discarded QS on TD. WTA swaps QC for AS in the pass. | −14.2 |
| 219 · 228/9 | S3 | hold/unknown | 7 | We led 2D, another defender discarded QS, S3 won JD. Our alternative lead suits change all responses. WTA still leads 2D. No direct same-suit stopper in the observed tricks. | −30.7 |
| 295 · 215/11 | S2 | wipe | 7 | AC, KC, AH went to S1. S1 discarded AH on our 6S and S2 won with QS, then ran diamonds. Assigning the moon to the pass recipient would identify the wrong player. | −2.2 |
| 315 · 226/6 | S1 | wipe | 3 | We received QS, AH, 5H. T5 on 3D we followed 5D. QD beats the recorded TD and captures the following KH. Another player could respond differently. Full-clue WTA prefers 5D 31.27 to QD 31.23. | −15.5 |
| 320 · 226/12 | S1 | wipe + T9 zero | 7 | At T9 we were fourth to JH, 7H, 6H. QH guarantees a point and prevents the moon, 2H ducks. The old zero-world tie selected 2H. Fixed full-clue WTA still selects 2H **69.19 vs 65.91** in 80 DD worlds. | −24.6 |
| 322 · 226/15 | S2 | wipe | 12 | 2C, QC, QD went left to S1. S2 kept control through diamonds and clubs and led QS late. No same-trick alternative handed a penalty to a different player against the observed responses. | −14.2 |
| 327 · 226/21 | S1 | intact, T5, T7–12 zero | 4 | We passed QS left. S1 led it, then AH, then controlled diamonds. Fixed WTA omits QS from this pass. S1 chose −26 and remained behind S2. Our modeled equity actually increased slightly. | +0.6 |
| 343 · 216/14 | S3 | wipe | 13 | We sent AD, KS, 7C right. From T5 our remaining nine cards were all hearts, while S3 kept leading non-hearts. The critical decision was before T5. This was the largest measured loss. | −49.8 |
| 357 · 225/15 | S3 | intact | 9 | We began at 69/75, passed AD, QD, 7D to S1. S3 led AS, QS, 9S, 8S, 6S, 4S during the hand. S3 chose −26. Very little hero equity was left at the start. | −0.1 |
| 364 · 225/1 | S2 | intact | 13 | S2 took the first heart at T3, led JH, QH and kept heart control before switching to clubs. We passed three diamonds to S1. Fixed WTA changes two cards in that pass. | −14.2 |
| 384 · 223/19 | S2 | intact | 13 | T2 was JS, QD, 5S, KS. Playing our QS fourth would take 13 and stop a future opponent moon before there was any visible penalty monopoly. WTA favors KS 40.12 to QS 25.37. Hindsight alone does not justify taking 13. | −29.5 |
| 395 · 214/11 | S1 | wipe | 2 | We received QS, KS, JH. Void in clubs on T2, we dumped QS second to 5C. S1 won TC. Fixed WTA also dumps QS. Compare retaining it against early void/lead control at this score. | −10.2 |
| 397 · 223/4 | S3 | wipe | 13 | We passed JC, QC, QD left. S3 ran diamonds and saved QS until T13. Fixed WTA preserves the pass. Late defense needs an entry before the run. | −11.3 |
| 409 · 221/3 | S1 | wipe | 7 | S1 led KS, then 2S, QS. Fourth seat could take with AS, chose 8S. Fixed full-clue WTA chooses 8S **31.37 vs 16.92**. There were no earlier penalties. S1 subsequently ran clubs. | −9.3 |
| 440 · 226/2 | S3 | intact | 11 | QS, KS, 9D went to S3. S3 controlled minors and later led QS. Fixed WTA retains the queen pass but substitutes QD for KS. Test the package and the recipient's voids. | −11.2 |
| 472 · 222/7 | S2 | wipe | 2 | We passed QS, 6C, 7C across. S2 won QS on JS and repeatedly led clubs, including both gifted clubs. Fixed WTA still sends QS and 6C. | −5.0 |

**Four more opponent moons are confirmed despite short histories.** Lines 169 (12 tricks, S1), 173 (9, S3), 194 (8, S3), and 292 (12, S3) each contain all 26 captured points **and** the matching score change. At 169, S1 led QH/JH and QS. At 173, S3 won an off-suit queen on AD, then ran hearts. At 194, fourth seat could already take QS with KS or AS on T2, before the first zero-world collapse on T3. At 292, S3 ran JH/QH/KH/AH after the first heart on T5. This brings the observed count to **21 confirmed**. The same check identified an extra own moon on line 358.

### Which defenses were available

I replaced our card with each legal alternative, preserving the led suit and the other three observed cards. Four of the 17 have a move that would give a penalty to someone other than the shooter under this narrow test (315, 320, 384, 409). Three are fourth-seat captures, independent of later replies. Line 315's T5 QD depends on the remaining plays. The other 13 need a different pass, lead, earlier sequence, or different play by another defender for this test to detect an escape. This is a one-trick diagnostic with hindsight.

At line 320 the opponent had 17 points before T9. Taking four with QH leaves only five outstanding. From the starting board 36/28/64/54, no one could reach 75 in that hand after the block. Ducking allowed the actual +26 terminal loss. Replaying with repaired rules but missing clues returns 2H at 71.62 vs QH at 65.68. Pairwise with restored clues also ducks. At T8 the fixed full-clue engine even marginally prefers expending QH under KH (73.49 vs 73.47 for 8H). **Test the decision to retain the stopper and the decision to cash it.** In contrast, the fourth-seat stops on 384 and 409 cost a full queen when the attack had yet to reveal itself. A blanket stopper rule would conflate these positions.

## Human behavior and self-play assumptions

**Moon attempts.** Intent is unrecorded. Humans completed 17/206 deals (8.25%, 17/618 opponent seat-hands). We completed 9/206 (4.37% per hero seat). By T8, a single opponent owning all points scored so far flagged 55 deals, 17 of which became moons. Requiring at least 16 accumulated points flagged 14, with 7 moons (50% precision and 7/17 recall). A single opponent owning all accumulated points at T10 flagged 32, including all 17. At T8 the monopoly plus a previous JH-or-higher heart lead flagged 12, with 4 moons. At T4 a monopoly of at least 13 flagged 25 with only 4 moons. An early queen alone gives weak evidence of intent. These are descriptive signals measured on the same 206 deals.

**Passing.** In 167 confirmed exchanges with 501 cards each way, opponents sent us **160 hearts** vs **108** sent by the historical IronHeart. The rank breakdown matters.

| Card or group | Human → hero | Hero → human |
|---|---:|---:|
| QS / AS / KS | 23 / 27 / 21 | 27 / 16 / 20 |
| AH / KH / QH | 5 / 15 / 19 | 11 / 21 / 19 |
| JH / TH / 9H | 26 / 19 / 21 | 18 / 12 / 9 |
| At least one of AH/KH/QH in triple | 36/167 | 44/167 |

These are unconditional frequencies of the observed transfer. An opponent's full pre-pass rack and its incoming triple from the third player are usually hidden. Of our **27 QS gifts, 4 recipients mooned (14.8%)**, versus **3/140 (2.1%)** other recipients. All four observed opponent moons on our QS gifts were by the recipient. Our bot chose when to pass QS, so the comparison is confounded by hand structure. In the 16 moon hands with known passes, current WTA replay of the pre-pass position selects the same triple in 4 and changes it in 12. It keeps the queen gift on 142, 440 and 472, and removes it on 327.

**Matched human pass decisions.** The 47 across-pass hands allow a stronger comparison. The sender is also the recipient, so their exact original rack equals their 13 publicly played cards minus our outgoing triple plus our incoming triple. I rotated their match scores and ran the bundled current WTA engine on each recovered pre-pass hand. Humans sent **52 hearts**, the engine **32**, from exactly the same **143 held hearts**. Humans and the model selected identical triples in only 6/47 cases, shared two cards in 25, one in 7, and none in 9.

| Card | Held across 47 racks | Human sent | Fixed WTA sent |
|---|---:|---:|---:|
| QS | 11 | 6 | 5 |
| AS | 20 | 12 | 8 |
| KS | 16 | 9 | 9 |
| AH | 11 | 1 | 3 |
| KH | 8 | 7 | 5 |
| QH | 12 | 4 | 2 |
| JH / TH / 9H combined | 36 | 19 | 14 |

Line 310 is a clean test case: the human passed AS/KS/QS, whereas fixed WTA passed 4C/7C/9C from the same hand. The 47 across passes control the initial rack and direction. Left/right behavior and the model used inside simulated opponent rollouts may differ from this full-search comparator.

The sender's **post-pass** suit length can be reconstructed from all 13 public plays. When humans sent 2+ cards of a suit, they ended void/singleton/2+ in clubs **7/12/25**, diamonds **4/6/18**, hearts **14/16/16**, spades **1/10/8**. Across two-card-or-more club/diamond gifts, 43/72 senders still held at least two in that suit. The sampler's short-suit signal should be probabilistic and suit-specific.

**Leading and discarding.** Humans led 568 clubs, 554 diamonds, 515 spades and 409 hearts in 2,046 leads (includes forced 2C). Across all hands, the first penalty trick had hearts alone 132 times, only QS 54 times, and both 20 times. A human won 36 of the queen-only breaks with a subsequent lead. They led hearts on 11/36, or **11/31** when holding a heart. Our bot led hearts on 0/15 comparable opportunities. Replaying those same 31 human positions with current WTA predicted **12** heart leads, with agreement on only 4 of the 11 actual heart leads. Raw hero-vs-human frequencies alone overstate this difference.

When void after T1, humans discarded QS on **90/155** legal opportunities to do so, hearts on **878/1,330** opportunities, and some penalty on **968/1,408**. Repeated chances by a holder are represented in those figures. Selecting just the *first optional* off-suit QS dump per deal (at least two legal cards) gives 92: humans dumped it in **63**, current WTA predicted **62**, both dumped in 47, only humans in 16, only the model in 15, neither in 14. A held queen after a refusal carries information, but that event is common enough to warrant testing the size of the sampler's `slough_no_qs_pen`. Direction and pass clues were unknown to the opponent replays.

## Where WTA equity moves

For score-based results, I evaluated the pre-deal and settled boards using the repository's WTA utility table. This uses its four score-gap axes, five-vertex simplex interpolation, tied-rank averaging and unique-lowest terminal rule. For ordinary hands, add reconstructed penalties to the starting board. For moons, match the observed board to the two legal branches, using the next board for the two delayed settlements. The table estimates the value of a board under its calibration distribution. A swing includes the deal, all four players' actions, and model error.

| Complete-hand outcome | Hands | Mean WTA swing, pp | Sum, pp |
|---|---:|---:|---:|
| Hero takes QS, no own moon | 44 | −12.04 | −529.55 |
| Opponent moon | 17 | −15.72 | −267.17 |
| Own moon | 9 | +33.64 | +302.73 |
| Other hands | 136 | +4.32 | +587.97 |

Across all 206, the net is +93.99 pp over separate positions. Under match pressure (maximum starting score within 26 of target), there are 63 hands, including 15 ordinary queen takes averaging −9.09 pp and four opponent moons averaging −8.60 pp. In the other 143 hands, the corresponding means are −13.56 pp (29) and −17.91 pp (13). Raw points can conceal the biggest errors under pressure. At line 454 we took just five points but our equity fell 41.6 pp: we finished 17 against a winner on 14. At line 407, seven points cost 30.0 pp when a different player crossed 100. On line 454 T11 the corrected search scored all three available discards approximately zero: the damage preceded the last queen dump.

I also replayed **all 2,131 nonforced choices** under corrected WTA and reconstructed clues. These are independent one-step re-evaluations on the historical path. Only include PIMC/DD rows where the historical card occurs in the fixed engine's top five when computing gaps. Exact-equivalence and zero-point shortcuts can return heuristic-scale numbers and were excluded. The gap is the fixed engine's top search score minus its score for the historical action. Search scores include small ranking adjustments. Adding these correlated gaps is not a match-win estimate.

| Tricks | Nonforced choices | Fixed top card differs | Comparable search scores | Mean gap | Gap ≥1 |
|---|---:|---:|---:|---:|---:|
| 1–4 | 663 | 302 | 564 | 0.361 | 56 |
| 5–8 | 717 | 315 | 613 | 0.581 | 64 |
| 9–13 | 751 | 104 | 496 | 0.548 | 26 |

**Midgame is the first search-replay priority.** It has the largest comparable mean gap and most ≥1 gaps. Late tricks collect the most raw hero penalties: 176 on T1–4, 378 on T5–8, 498 on T9–13 (successful own moons excluded). Passing is a separate intervention because a different triple alters the post-pass hands and can change every subsequent trick. The archive cannot apportion actual causal WTA loss across these stages.

**A score-pressure test with an observable counterexample.** Line 363 (225/22), target 75, started 71/52/64/47. Fixed WTA favors leading QS on T8, T9 and T10. At T10 it assigns QS **100.00** and the historical 2H approximately zero. Pairwise with the same clues still picks 2H. There is a legal defense in the actual deal: against QS, S1 can discard 4C and retain KH/9H/4H. Hero has only 2H/TH/JH left. S1 can then guarantee taking a heart by keeping KH until needed, denying the moon. Hero had already taken seven and was over target if scored normally. The fixed objective identifies the necessary gamble, but its 100-point root estimate materially overstates certainty against a defender willing to stop it. Include this deal in a search test that varies how a losing defender breaks equal-utility ties.

### All 44 ordinary queen captures

The cohort contains 53 queen captures by us, nine in successful own moons. On the other 44, we took **737 total points**, including **572 from queens**. There were 11 queen tricks early, 16 midgame and 17 late. Lead suits were spades 16, clubs 10, diamonds 8 and hearts 10. In 17 the historical engine listed only one legal card. On 11 others a lower card in the same suit would have lost the queen trick against the three observed cards. **On every one of those 11, the queen had yet to appear when we chose.** This calls for modeling a player's likelihood of dumping behind us. Taking a known queen by mistake is a different failure.

The ledger uses the physical line number, raw points, trick of capture, hero card, a lower same-suit escape if one existed, and the top card from fixed WTA replay with all recoverable clues. A dash means the method did not find a same-suit action that transferred the queen that trick. Changing leads or keeping a personally held queen can change subsequent play.

| Line | Raw pts | Trick | Hero | Same-suit queen escape | Fixed WTA |
|---:|---:|---:|---|---|---|
| 137 | 16 | 10 | 6C | 3C | 6C |
| 146 | 13 | 2 | AS | — | AS |
| 150 | 17 | 10 | 8H | — | 8H |
| 163 | 15 | 10 | QH | 2H | 2H |
| 165 | 19 | 8 | KC | 4C/7C | KC |
| 171 | 17 | 13 | AS | — | AS |
| 179 | 17 | 8 | 7H | 2H/4H | 4H |
| 184 | 13 | 3 | QC | — | QC |
| 188 | 16 | 10 | 5H | 2H | 5H |
| 190 | 17 | 7 | TD | 2D | KD |
| 195 | 17 | 6 | QS | — | QS |
| 202 | 16 | 5 | 9C | 3C/4C/5C/6C | JS |
| 208 | 14 | 8 | 5D | — | 5D |
| 220 | 13 | 5 | QC | — | QC |
| 222 | 23 | 6 | QS | — | QS |
| 223 | 20 | 5 | QS | — | QS |
| 226 | 14 | 3 | AS | — | AS |
| 235 | 17 | 6 | 6D | — | 6D |
| 243 | 22 | 5 | KS | 6S | 6S |
| 248 | 25 | 3 | AC | — | AC |
| 250 | 16 | 7 | 8H | — | 8H |
| 253 | 16 | 13 | AH | — | AH |
| 268 | 14 | 10 | 6C | — | 7D |
| 274 | 19 | 13 | QS | — | QS |
| 283 | 18 | 8 | JD | — | 5H |
| 289 | 23 | 12 | QS | — | QS |
| 290 | 15 | 12 | KH | — | KH |
| 325 | 23 | 12 | 4C | — | 4C |
| 334 | 20 | 11 | 7H | 4H | 7H |
| 340 | 13 | 8 | 4D | — | 4D |
| 348 | 21 | 12 | QC | — | QC |
| 350 | 13 | 4 | QS | — | QS |
| 360 | 13 | 4 | QS | — | QS |
| 377 | 14 | 7 | KS | — | KS |
| 392 | 13 | 2 | QS | — | QS |
| 416 | 19 | 6 | KS | — | KS |
| 418 | 14 | 13 | 7D | — | 7D |
| 431 | 17 | 12 | TH | — | TH |
| 435 | 20 | 3 | KS | — | KS |
| 439 | 13 | 2 | AD | 3D/4D | 4D |
| 459 | 16 | 9 | KH | 7H | KH |
| 461 | 18 | 11 | 3D | — | 3D |
| 465 | 14 | 4 | QS | — | QS |
| 470 | 14 | 4 | AC | — | AC |

On four of the eleven same-suit opportunities the fixed engine chose the lower escape (163, 179, 243, 439). It still played the historical card on 137, 165, 188, 334 and 459, chose a higher diamond on 190 and switched lead suits on 202. Twelve of the 44 records had a demonstrable pass wipe. Only 435 had any recorded zero-world choice, and that happened on T9–10 after the forced T3 queen. No queen capture decision in these 44 had a logged zero-world top candidate.

- **25 points, line 248.** On T3 S2 led 3C, S3 discarded AH, we played AC, and S1 discarded QS. Our smallest club was 7C. All six legal clubs beat 3C under the observed responses. The only heart that went elsewhere was KH on T4. By T11 our hand contained only high clubs. Test earlier shape and exit planning. Line 237 is a second 25-point loss in a 12-trick record. Our T4 lead of 2D let S2 take JH, permanently ending our shoot. We later collected the entire remaining 25, including QS on T10. These cases should not be scored as 25 separately avoidable points on the queen trick.
- **23 points, lines 222, 289, 325.** On 222 we won three straight clubs with a heart each, then voluntarily played QS on 9S with TS available. Fixed WTA still picks QS. On 289 the T12 queen was forced. On 325 both remaining clubs won against three offsuit cards on T12. Separate forced lower bounds from failed moon attempts when labeling training data.
- **22 points, line 243.** Second to 7S, we chose KS over 6S and the next player played QS. Fixed WTA chooses 6S, 17.64 vs 17.23. **20 points, line 435.** T3 KS was forced against QS. The important choices came later with all penalties still ours. On T6 current WTA prefers AD over 7C by 31.8 score units, and on T7 QH over 6H by 60.2. The old zero-world turns came later.
- Beyond the 44, eight partial records already show an ordinary hero queen capture: 237 (25), 286 (16), 356 (13), 359 (15), 383 (16), 388 (17), 434 (13), 455 (18). Each count is corroborated by the score delta. The main comparison uses complete hands consistently.

## Match and lobby economics

I grouped consecutive rows until the terminal outcome flag, including rematches at the same table. Each of the 29 segments starts with a zero board. For 26 the final scores reached target, including seven unique hero wins. Three segments ended below target with a negative server outcome (lines 257, 331, 428). The cause of an interruption is unknown. Absolute chair was absent from the old recorder, so seat advantage and a best chair cannot be estimated.

| Target | Segments | Score finishes | Hero wins | Median first-deal to score finish | Rating changes observable at next start | Sum of those changes |
|---|---:|---:|---:|---:|---:|---:|
| 75 | 20 | 18 | 4 | 11.30 min | 19 | −91 |
| 100 | 7 | 7 | 2 | 13.61 min | 7 | +59 |
| 150 | 2 | 1 | 1 | 11.61 min (one finish) | 2 | +62 |

The first-to-last **start rating was 1192 → 1222 over 6.087 hours (+4.93 observed rating/hour)**. All 353 row-level end ratings equal their start rating. The last match ended with us on 24 and the other players on 67/87/56, a score-confirmed win, but its rating credit is outside the file. The target rows include interruptions where a later rating is visible. Opponents and table choice were selected, and the two 150-point outcomes are much too few to optimize around.

- 87/87 opponent entries at segment start had a rating, spanning **904–1655**. Median within-table max–min was 165, maximum 506. Against tables whose opponents averaged below our rating, we won 2/13 score finishes, compared with 5/13 against higher averages. No table-choice intervention or record of rejected seats exists.
- 25 matches had a seven-minute clock and four had ten minutes. All complete post-promotion hands reported the same room label `#200...` and room count 11. Observed between-segment gaps totaled **21.54 minutes** across 28 gaps (nearest-rank median 38.0 seconds, max 164.2). They include scoring, rematch and lobby time. One watchdog event said `ghost_table_timeout` with 1,110,833 ms since joining. This exceeds observed gaps and cannot be read as 18.5 minutes of idle lobby time. No disconnect event or recorded hero timeout occurred, but the hand recorder does not cover every minute in the lobby.
- Post-boundary native log: 3,183 successful play calls, 203 successful pass calls, 20 failed moon-choice requests (missing `hand`, the known schema issue), two invalid play JSONs. Standalone native eval rows lack a hand ID and include diagnostics, so assigning the invalid play requests to live losses is unsupported. All ten recorded hero moon decisions used the JS fallback (six minus, four plus). Across the whole overnight eval file the two invalid plays and 28 failed moon requests are the only recorded failures.
- Native play latency p50/p95/p99/max was **4/104/432/620 ms**. Pass was **72/78/82/85 ms**. Across recorded post-boundary HUD decisions it was **16/114/435/942 ms**, 3,390 native and one WASM after a fetch failure. No evidence supports reducing search strength to save native think time. Retain the preference for fuller eligible tables. Re-evaluate target and rating weights prospectively after recording the available alternatives and final rating.

## Wave 2 experiments in order

1. **Give moon defense an adverse-continuation branch.** In `pimc.rs` compare normal rollout continuation against a weighted shooter policy when one opponent owns all points. Compute whether cashing a stopper now guarantees another nonzero scorer, and whether ducking leaves another guaranteed entry. Use the score LUT on each settlement, including ±26. Start with line 320 T8/T9 as the positive case, and 384 T2 / 409 T7 as expensive premature stops. Test both win equity and the cost of unnecessary queen captures on ordinary controls.
2. **Represent risk from the pass recipient.** For each shortlisted triple in pass rollouts, record who controls QS, which side-suit cashing cards move with it, and probability the recipient sweeps or gains an uninterrupted lead. Try an additional opponent-policy mixture that retains AH and passes middle hearts at the observed rates. Benchmark paired worlds on lines 142, 327, 440, 472 and on the 23 other queen gifts. Use identical sampled starting hands for all triples. A universal queen-pass penalty would confound initial shape and can harm strong passes.
3. **Fit discard and pass evidence conditionally.** Calibrate `pass_log_likelihood` and the penalty for declining to slough QS using eligible choices, trick position, suit lengths, prior pass evidence and current point monopoly. Use shrinkage across opponents. The 63/92 vs 62/92 matched dump result favors improving which situations trigger the dump. Compare on a match- or player-held-out set and measure both card likelihood and realized WTA in replay tournaments.
4. **Stress terminal play with indifferent defenders.** Add a defender continuation that denies a live moon when the defender's own WTA options tie, then report the spread versus the existing endgame policy. Line 363 T10 supplies a legal refutation of 100% certainty on the actual deal. At line 454 test score-directed QS dumping *before* the last ranked-zero choice. At line 435 compare own-moon continuation at T6/T7 before any 0w fallback. Rank model disagreement by score pressure as well as points taken.
5. **Measure actual Elo/hour after the fixes.** At minimum capture model/build hash, absolute seat, table candidates and gate settings, join/start/end/rating-update timestamps, and the persisted public trick at any history loss. Log the latest delivery state of a command separately from its observed card. Match the next rating update to the finished match. Use prospective alternating selection policies at comparable times before changing the target-score preference.

## Extension changes and verification

- **PlayOK bridge.** Replayed hand and pass frames cannot restore an acknowledged older rack. Duplicate table-open frames keep the same hand-log identity. A fresh connection or room clears stale table state, and late messages from a superseded socket cannot retake control. Rematches invalidate old prompts, previous scores and turn state. Incomplete or incoherent public history uses server-legal choices instead of a fabricated PIMC view. An unknown single-card rule authorizes no play. Server legality still permits a heart lead after the queen.
- **Autoplay and tables.** Commands carry the table/hand/turn key and both moon signs are validated before wire transmission. A stale native reply can no longer clear the next request's watchdog, repaint the previous move, or leave an old clickable recommendation during evaluation. A pending table creation gets time to acknowledge, delayed table hops re-evaluate current seats, and a seated game survives three minutes of silence. A terminal or disconnected table still has recovery. Post-match wait accounting restarts when the match ends.
- **Moon choice, backend and recording.** The HUD gives a pending exact moon decision a bounded window, refreshes when the DP reply arrives, and preserves a fallback if the backend fails. Its WTA fallback recognizes a tied minimum as continuing under the engine's rule. A native HTTP-success response with `ok:false` now tries bundled WASM for play/pass as well as moon decisions. Generic WASM moon requests include the mode. The hand recorder captures site-supplied legality separately from engine legality, absolute seat and epoch, waits for score settlement on PlayOK, and avoids attaching synthetic lobby zero scores to a finished hand. The HUD requests just the log count from the worker. The popup still receives the full export.
- **CardGames.io page bridge.** The manifest loads `page_bridge.js` on CardGames.io and `playok_bridge.js` on PlayOK. The former now publishes the UI's legal cards and checks the intended hand/selection before committing a pass. These changes protect callers of the shared HUD; they do not contribute to the measured PlayOK rates.
- **Verification.** `node scripts/test_playok_bridge.mjs` exercised the bridge, HUD and service worker offline with deterministic timers, replacement WebSockets, mock native responses and the real bundled WASM plus models. All 18 test groups passed. The traces contain parsed histories rather than raw network captures. Production browser timing, the behavior of live opponents after alternative plays, and future rating/hour remain unverified.
