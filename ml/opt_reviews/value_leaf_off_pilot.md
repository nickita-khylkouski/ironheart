# Value leaves disabled: development pilot

Decision: inconclusive; retain the existing .35 value blend. This pilot supplies no evidence sufficient to disable the value head or establish a strength difference.

The native GM-ultra, target-75 experiment completed development families 1004096–1004111: 16 independent paired deal families and 64 full matches per arm, four seat rotations each. Candidate disabled only neural value leaves in play and pass continuations. Control and defenders retained .35. All three model CRCs, DD blend 1, DD LUT, 108 ms DD budget and pass K16 matched. The report executable CRC is `8cf4bfba`. This binary used the tie-correct solver before the later lexicographic-ceiling optimization; results must not be combined with reports from that later executable.

The candidate earned 12.5 first-place shares and control 13.3333, a difference of −1.3021 percentage points. The paired 10,000-family-bootstrap interval is [−14.8438, +11.4583] pp. This interval is wide. It neither establishes harm from disabling value nor establishes that the default value contribution improves strength.

The arms played 507 and 544 hands. Ordinary-Q takes were 107/401 and 122/445 ordinary hands. The paired queen-rate difference interval spans zero. Conceded moons and latency are diagnostic outcomes, not alternative promotion criteria. Compilation and other tests/probes overlapped portions of the four-worker run, so these are not quiet-host serial latency measurements. No final families or live deployment were used.

[Raw report](value_leaf_off_dev1004096_16.json) preserves all family shares, per-arm hand denominators, configuration and executable fingerprints. The command was:

```sh
RAYON_NUM_THREADS=4 target/release/ironheart arena-wta \
  --tier gm-ultra --target 75 --models models \
  --research-profile production --control-profile production \
  --value-leaf-blend 0 --pool development --first-family 1004096 --families 16
```

Next mechanism experiment: count actual first leaf queries satisfying the independently proved public sweep condition, then compare those leaves with exact rule-aware settlement while retaining policy and all other settings. This narrows the intervention to a demonstrably wrong representation case. Its frequency and strength effect remain unmeasured.
