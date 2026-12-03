# Training status and experiment guide

Status captured December 3, 2026, starting from code commit `1bf940d`.

## Current production

The deployed native PlayOK GM Ultra service uses v6 PlayNet, v7 BeliefNet and v5 PassNet. The three payloads in `models/` match the remote service machine's model files at this audit. Version numbers describe training experiments, not a single synchronized release of all three components.

- PlayNet supplies policy logits and a factored distribution of hand outcomes used to estimate match utility at search leaves.
- BeliefNet supplies hidden-card ownership potentials. Rust applies public constraints and exact capacity DP when sampling complete deals.
- PassNet ranks triples for the shortlist that Rust evaluates using common-world continuations.
- Rust search combines these learned components with heuristics, simulations and determinized endgame solving. Neural-only GPU results do not measure the entire deployed decision path.

Production hashes and candidate artifact locations are recorded in [the inventory](experiments/checkpoint_inventory.json). The v7 belief promotion rationale and original test interval are in commit `40a4ed5`. Its positive point estimate had an interval including zero; it is not proof of a precise strength gain.

## How training worked

The GPU trainer batches simulated Hearts hands, collects learner trajectories against a mixture of current, historical, frozen and heuristic opponents, and updates play using PPO plus value and auxiliary objectives. It learns belief from hidden ownership labels with constrained-board objectives. Passing uses sampled candidate triples and continuation utility targets. Integer quantization-aware training prepares exports for Rust inference. The exact v7/v8 settings, anchor hashes, runtime and export records are preserved in [v7 summary](experiments/v7_train_summary.json) and [v8 summary](experiments/v8_train_summary.json). Earlier v6 training metrics are in [v6 metrics](experiments/v6_metrics.jsonl).

The v7 summary's `promoted` field denotes the GPU trainer's local gate, not a later production deployment decision. Production selection is a separate Rust full-match gate. An experiment name or better training metric does not itself establish improvement.

## Why v8 was held

V8 completed 1,863 updates in a 55-minute budget and exported all three heads, but its summary records no GPU head promotion. Subsequent Rust development screens failed to establish an improvement for play or belief. The final-export comparisons did not isolate policy from value within PlayNet.

The [transfer diagnosis](../ml/opt_reviews/v9_transfer_diagnosis.md) is the detailed evidence and proposed recipe:

- Value prediction improved on frozen positions and eligible Rust leaves. Its effect on full-match strength remains unresolved.
- Policy changes alter simulated continuations as well as root priors. Better prediction loss alone cannot establish better action ordering.
- Belief accuracy moved in opposite directions across opponent populations. Extra queen captures are counts without sufficient denominators/traces for causal attribution.
- Pass proposals lost coverage of good triples in independent continuations. Noisy sparse targets, shrinkage toward equal utility and lack of an incumbent-retention objective are plausible causes. Their individual causal effects were not isolated.
- The GPU and Rust paths differ in opponent policies, available pass knowledge, passing shortlist construction and search. Training must represent those deployment queries.

These are findings and hypotheses with different levels of evidence. The reports preserve that distinction. Older plans and patches are historical proposals; inclusion here does not mean they were implemented or accepted.

## Next experiment: value only

Implement the proposed targeted trainer and prepare a versioned replay dataset before starting another H100 job. The runnable play-control command in the diagnosis is not the proposed value-only recipe: the latter requires new switches, losses and a teacher manifest.

1. Freeze the v6 trunk, policy and tactical projections, v7 belief and v5 passing. Optimize only the play outcome/value projection. Verify exported policy logits and frozen parameters remain identical.
2. Collect frozen-GM positions and sibling counterfactual continuations, matching Rust's actual leaf windows, actor views, partial pass knowledge, score states and deployment rule settlement. Retain all four seat utilities and common-world identifiers.
3. Split by whole deal/match families before fitting. Use separate training, selection and untouched final sets. Previously used final families are no longer fresh evidence for another selected candidate.
4. Fit outcome likelihood, calibrated event probabilities, four-seat match utility and differences between sibling actions. The coefficients in the diagnosis are initial hypotheses, not validated optimal settings.
5. Gate fixed-position calibration and branch ranking first; then run paired Rust matches with seat rotations, the same frozen opponents and equal wall-clock thinking budgets. Report family-level uncertainty and latency. Keep production if the result is unresolved.
6. Train policy, passing and belief in separate follow-up experiments. Evaluate passing by shortlist coverage/regret under production continuations, and belief by constrained reconstruction plus downstream decisions across opponent populations.

At capture time, no targeted v9 trainer, teacher replay manifest or v9 checkpoint exists in this repository. No v9 H100 job was launched by this documentation update.

## Evidence and storage

All existing top-level reports, probe sources, result JSON and the experimental patch in `ml/opt_reviews/` are archived in Git. Start with the transfer diagnosis, v8 transfer audit, v9 wave-3 results and v9 GPU speed report. Reports may refer to temporary files, external volumes and local datasets that are not part of the repository. They preserve experiment rationale and reported evidence; they are not a complete reproducibility bundle.

Production model payloads are tracked. Large local candidate binaries and optimizer checkpoints in `models_v6/`, `models_v7/` and `models_v8/` are inventoried by hash but are not uploaded in this documentation commit. Raw live-game logs and `ml/data/` remain local. Python caches are not evidence. A complete portable archive still requires durable checkpoint and dataset storage with resolvable artifact references.

## Contributing experiment ideas

Read this guide and the [v9 transfer diagnosis](../ml/opt_reviews/v9_transfer_diagnosis.md) first, then inspect current code: archived reports describe the commits they reviewed and may contain superseded proposals.

Add a separate Markdown proposal under `ml/opt_reviews/` using a descriptive filename. Include:

- The concrete failure or opportunity, supporting evidence, and what remains hypothetical.
- The proposed mechanism and the smallest experiment that could disprove it.
- Code commit, component/checkpoint hashes, rules, target scores and opponent population.
- Which components remain frozen, dataset provenance and disjoint train/selection/final deal families.
- Reproduction commands, estimated compute, primary metric, uncertainty method, latency budget and promotion/rejection criteria.
- Results and artifact locations once run, including negative results and unresolved limitations.

Distinguish proposed commands from commands actually executed. Do not infer match strength from training loss, greedy GPU gates or live rating alone. Preserve existing reports as historical evidence and explain corrections in a new dated note. Link new proposals from this guide so subsequent contributors can find them. Experimental patches in reports are not automatically accepted changes to production.
