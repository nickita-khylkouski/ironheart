# PlayOK verification · December 3, 2026

The retained changes settle shared first, recover verified public history and pass clues across reconnects, and join native evals to hand records by ID. Both T7 search candidates lost win share on the held-out pool. Production keeps its existing DD threshold, node limit and 108 ms clock.

## Paired WTA

Each comparison used 64 deal families, four focal rotations and three production control opponents, for 256 matches per arm at target 75. Both arms used shared-first settlement, identical checkpoints (CRC32 play `6732393e`, pass `d8ba5ee5`, belief `cf606d89`) and the production GM clock. Intervals use 10,000 paired family bootstrap draws. Column latency is candidate p95/p99 in milliseconds. Deep DD covers searches at six or seven tricks remaining.

| Pool and candidate | Win shares, candidate / control | Δ win share, pp (95% CI) | Δ log-odds Elo (95% CI) | Play ms | Deep DD ms |
|---|---:|---:|---:|---:|---:|
| Development, T7 rollout | 71.33333 / 67.83333 | +1.367 (-3.906, +6.641) | +12.001 (-34.986, +58.982) | 113.600/153.667 | 124.357/144.350 |
| Final, T7 rollout | 58.83333 / 67.50000 | -3.385 (-8.073, +1.367) | -31.681 (-77.227, +12.770) | 107.765/143.452 | 118.448/140.627 |
| Development, 12k nodes | 69.83333 / 62.33333 | +2.930 (-0.977, +7.031) | +26.598 (-8.949, +64.254) | 66.908/108.019 | 108.023/113.724 |
| Final, 12k nodes | 61.16667 / 67.00000 | -2.279 (-6.445, +1.823) | -21.105 (-59.787, +16.779) | 56.209/108.013 | 108.022/108.146 |

Full-match results are for GM. Native GM-ultra was tested on the archived positions below. The supplemental GM-ultra rollout arena was stopped after the failed GM final and latency gates and contributed no match results. The development comparison ran alongside other local work. Results from each row use that row’s own control.

## Native GM-ultra replay

The archived column is the logged recommendation and EV. The four replay columns use the same public prefix and model files on a quiet host. Each entry gives the top card and EV in engine utility points. The old native executable gives a same-host control for the settlement change. Historical A rows lack per-request build identifiers.

| Position | Archived | Classic replay | Retained shared first | 12k cap | T7 rollout |
|---|---:|---:|---:|---:|---:|
| A515 T6 | 6H 64.12735 | 6H 66.24120 | 6H 66.29060 | 6H 66.29060 | 6H 66.29060 |
| A542 T6 | 6H 33.70287 | 6H 33.37018 | 6H 33.39895 | 6H 33.39895 | 6H 33.39895 |
| B2 T3 | KS 68.59854 | KS 68.59854 | KS 68.79650 | KS 68.79650 | KS 68.79650 |
| B2 T8 | AD 7.50000 | AD 7.50000 | AD 7.50000 | AD 7.50000 | AD 7.50000 |
| B6 T7 | 6H 46.06804 | QH 44.54080 | QH 44.59943 | 6H 45.10195 | 6H 45.84571 |
| B9 T3 | 9H 69.91509 | 9H 69.91509 | 9H 70.25054 | 9H 70.25054 | 9H 70.25054 |
| B18 T3 | AH 30.83711 | AH 30.83711 | AH 29.45050 | AH 29.45050 | AH 29.45050 |
| B18 T9 | QS 36.07801 | QS 36.07801 | QS 36.13242 | QS 36.13242 | QS 36.13242 |
| B24 T7 | KH 81.98861 | KH 74.98389 | KH 75.03575 | KH 80.18723 | KH 78.73389 |

At T7 the live GM-ultra node allowance is 900,000 per world. Timed roots consume complete blocks of four. An unfinished block contributes zero results. On B6 the quiet retained search solved eight of twelve worlds and played QH. The same executable under load solved one of four and played 6H at 44.82868. On B24 the quiet retained search solved five of eight worlds and still led KH. The quiet node cap solved zero of eighty worlds at each root. Its eighty fallback estimates favored the duck and the high lead. Across all twelve historically four-world roots under load, the cap solved 9/620 completed worlds versus 45/56 under the original node allowance and shared-first utility.

Nearest-rank native latencies use the 349 B plays with complete prefixes and native decisions. The DD column uses the site-compatible server tag, which classifies 181 by remaining card count and includes forced plays. Actual DD uses the returned search reason. Timings use the server’s integer milliseconds.

| Policy | Quiet play p95/p99 | Quiet DD-tagged | Quiet actual DD | Loaded play | Loaded DD-tagged | Loaded actual DD |
|---|---:|---:|---:|---:|---:|---:|
| Classic | 108/108 | 108/108 | 108/108 | 134/162 | 118/126 | 118/126 |
| Shared first | 108/108 | 108/108 | 108/108 | 140/163 | 118/120 | 118/120 |
| 12k cap | 23/108 | 29/108 | 59/108 | 135/179 | 111/119 | 116/119 |
| T7 rollout | 19/108 | 28/108 | 64/108 | 135/174 | 108/125 | 110/118 |

## Settlement and GPU mirror

B9 at 43/60/43/88 changes from [49.31302, 1.28621, 49.31302, 0.03018] to [50, 0, 50, 0]. The hero’s starting utility at 38/56/43/71 changes from 65.48860 to 65.56589. At 43/60/43/74 it changes from 48.318592 to 48.42258. Shared WTA credits divide one first place across tied leaders. The observed +22 rating is an individual settlement.

1. For rules ID 3 load `src/core/utility_table_shared_first.bin` (SHA-256 `90404c541c65be048629e7e40abbc86e00b5a30877e9429f4ff76a7a18c16ba6`). Keep the existing three-u16 cell encoding, axes, unscaled gaps, five-vertex interpolation, tied-rank averaging, and live tiebreak. ID 1 keeps classic overtime and ID 2 keeps pairwise payouts.
2. For positive target and `max(scores) >= target`, bypass interpolation and the live tiebreak. If `low = scores == min(scores)`, return `100 * low / sum(low)` in original seat order. U01 divides by 100. Evaluate both saturating moon branches using this function and prefer +26 on equal shooter utility.
3. In the GPU match arena freeze each row as soon as it reaches target. Return fractional focal-seat first credit. Pair differences of shares and resample whole families. Boolean argmin and boolean discordance discard ties.

The new table was calibrated on 500,000 Gen7 hands, seed 20260707, with 123 distinct outcomes and 4.35% moons. Recalibration reproduced the file byte-for-byte. Using the identical hand distribution for classic and shared settlement isolates the tie rule. At 1, 2, 4 and 6 points below target the mean absolute differences at decoded grid knots are 0.026456, 0.026010, 0.025232 and 0.023412 utility points after the 99.8 live scale. The maximum is 0.564977 on each slice. Compared directly with the shipped classic bytes the corresponding means are 0.048253, 0.046904, 0.044186 and 0.047152, maximum 0.656349. These unweighted grid summaries precede tied-rank averaging.

## Continuity and verification

Recovery requires a matching seat, table, target, board and reconstructed post-pass rack. The bridge replays newly observed trick frames, verifies ownership and lead order, checks the site’s exact legal set and restores the hand serial and epoch. Short late-hand racks require corroborating public cards. Missing public plays use the site-mask fallback. Per-attempt UUIDs and recorder-segment UUIDs correlate retries and superseded requests. Native builds carry an executable CRC32 and WASM builds carry the module SHA-256.

Cargo passed 156 tests with zero warnings and five ignored. All 20 bridge simulations passed against the rebuilt WASM, including reload during pass settlement, socket reconnect with storage disabled, stale board/rack/target rejection, and exact B9 moon-branch utility. A loopback native smoke test joined the saved hand and eval by both IDs and verified the same build fingerprint. No rated match was played or deployment performed.
