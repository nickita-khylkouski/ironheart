# Endgame and rule audit

Inspected shared checkout e70d5b9. The two external patch files and their earlier play history were unavailable. This audit independently reproduced the mechanism on a different deal.

## Cache-dependent winner

Starting from a hold deal, SmallRng seed 90210, trial 3929 (zero based), a uniform legal rollout left three tricks. The board was [56, 50, 68, 74], target 75, shared-first settlement. The example contains the full deal and all 40 plays. At the 10♦ root move seat 2 received 0 cold versus 100 after warming the solver on the clubs/diamonds permutation. Seat 1 received the complementary payoff. Both calls completed exactly with deadlines disabled. The reported external 6♣/7♦/9♠ hand and its 14-node count were not reconstructed.

The former search accepted the first primary optimum and could exit at a primary ceiling. Suit-dependent ordering, TT moves and killers could consequently choose different continuation winners. The new strategic assumption maximizes the acting seat’s utility first, then each other seat's utility in clockwise order on exact ties. This can change an ancestor's best action. Suit permutations preserve that ordering, and rotating seats rotates the preference sequence. TT entries retain absolute seat order and the key includes absolute leader and ownership. Raw-card hints only affect visitation order.

Node selection, the final-points shortcut and best-move selection now use this preference. A primary upper bound alone cannot end a search. The componentwise maximum is sufficient when a child actually attains it. Strict parent rejection and strict pairwise Korf rejection still exclude only children that lose on primary utility. A node budget or deadline can still yield incomplete results. Fewer exact cutoffs can reduce fixed-clock completion rates. Production latency and playing strength were not measured.

Run `cargo run --release --example audit_endgame_ties` for legal history replay, full vectors under suit permutation and all four seat rotations, and cold/warm agreement for the PIMC root-action API. The Rust library tests also compare against an exhaustive oracle and exercise node budgets and deadlines.

## PlayOK heart lead

Kurnik explicitly exempts a hand containing only hearts or hearts plus Q♠ from the unbroken lead restriction. This is the published rule. No live table was observed. [Kurnik rules](https://www.kurnik.pl/kierkiam/zasady.phtml)

The fixtures construct 52 distinct cards and replay an opening 2♣, A♣, 3♣, 4♣. The winner retains Q♠ and eleven hearts. Modern PlayOK permits all twelve leads. Historical profiles permit Q♠ alone. Rust and GPU select the modern profile using the existing Q♠-breaks-hearts switch. An unbroken heart lead in that profile establishes club and diamond voids plus a penalty-only remaining hand. The existing penalty-only mask already excludes every nonqueen spade in the Rust sampler and GPU card domain.

Parent integration must route both public API replay paths, Rust canonical observation history, and neural-belief validation through the same inference. The Rust observation legal-mask helper, dataset validator and heuristic rollout must also use profile-aware legality. Python dataset and observation owners need matching replay semantics. The four-argument Rust legal_moves entry point retains historical behavior. The profile-aware entry point is legal_moves_with_profile. An end-to-end API/observation replay of the opening-ace fixture is an integration check.

## Local verification

The final release library suite passed 151 tests with five ignored. The three-trick oracle test covered 478 seeded positions across all three match objectives, comparing complete node vectors and each legal PIMC action value. The four-rotation audit example passed. The CPU tensor rule fixture passed for rule IDs 1, 2 and 3. Environment/observation parity passed for IDs 2 and 3 at target 75. These checks used the shared checkout, including concurrent changes by the other owners.

## Parent integration update

The parent completed Rust API, canonical-observation, belief-validator, dataset-legality and heuristic direct-call integration. The cross-path retained-QS fixture passed for both a partial heart trick and completed history. The Rust library suite passed 153 tests with five ignored. A later review also identified the pre-existing best_move exactness claim: the API now returns None for incomplete solves and all callers were migrated; targeted budget and terminal tests passed.

The integrated WASM package was rebuilt with scripts/build_wasm.sh and passed the real-runtime heart-lead fixture and all three model-hash checks. No live deployment was made. Both offline training readers now reject unsupported observation schemas, with a regression that mutates only the header and leaves the payload CRC valid. The arena gained a candidate-only --value-leaf-blend option, with its effective value and executable CRC included in report compatibility. Production defaults remain unchanged except for the documented correctness changes in this source revision; live production is still the prior binary.
