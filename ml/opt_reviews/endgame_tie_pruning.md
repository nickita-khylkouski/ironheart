# Tie-correct terminal ceilings

On the 32 fixed cold PlayOK shared-first positions, the lexicographic cutoff reduced searched nodes by 36.4% against the previous tie-correct solver. Both runs used a 400,000-node cap and no deadline. All fixture identities and probe settings matched, and all per-card payoff vectors matched exactly on the 29 jointly completed positions.

| Solver | Completed | Total nodes | Median nodes | Summed solve time |
| --- | ---: | ---: | ---: | ---: |
| Previous tie-correct solver | 29/32 | 2,077,653 | 4,867.5 | 104.82 ms |
| Lexicographic ceiling | 32/32 | 1,322,104 | 1,872 | 76.29 ms |

Positions 8, 12, and 28 previously exhausted the cap. They now finish in 376,704, 327,630, and 52,145 nodes respectively. These three have no complete reference vector in the previous capped run. For historical context, e70 used 1,238,210 nodes on the same positions with its older tie semantics.

## Why the cutoff preserves a complete result

An exact max-n decision selects a child vector. By induction, each such vector is a terminal payoff. The existing bounds enumeration covers the reachable terminal allocations and may include unreachable ones. For each acting seat, the solver now retains the enumerated vector that wins the existing clockwise lexicographic comparison. Once a child attains that vector, examining another child cannot improve any tie-break component. An unreachable ceiling simply cannot trigger the cutoff. The comparison uses full FP32 vector equality. Existing budget and exactness propagation still applies.

Queen-recipient and moon restrictions apply before a vector enters the envelope. Zero remaining points gives every seat the same sole ceiling. An empty enumeration leaves negative infinity in every ceiling component, which cannot match a finite payoff. The cache key includes the score context generation and separates empty and unrestricted queen masks. Each entry occupies 128 bytes, up from 64, adding 256 KiB per 4,096-entry cache.

## Verification and cost

The release endgame tests include the 478-state unpruned oracle and a direct comparison of all four ceilings to independently sorted terminal allocations in 400 envelope cases. The tie reproducer checks cold and warm caches, suit swaps, and seat rotations. The raw probe is in `endgame_work_tie_bound.json`.

On this busy host the recorded elapsed time per counted node was about 50 ns before and 58 ns after. This mixes cache misses, node types, and changed tree shapes. It does not isolate the CPU cost of computing ceilings or establish quiet-host speed. The probe measures solver work and completion only.
