"""CPU regressions for gate-ply Gibbs gradients and the v8 QAT training transition."""
import hashlib
import json
import math
import os
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F

import gpu_train as train
import ihbn
from gpu_belief_dp import exact_dp_belief_loss_gpu, exact_ply_nll
from gpu_env import apply_passes_gpu, deal_hands_gpu, encode_rollout_step_gpu, legal_mask_gpu, step_gpu

ROOT = Path(__file__).resolve().parent.parent


def test_shared_first_and_exact_test():
    from gpu_match_arena import paired_result, playok_settlement
    boards = torch.tensor([[43,60,43,88], [75,12,12,12], [75,75,75,75], [43,60,43,74]])
    ended, shares = playok_settlement(boards, torch.full((4,), 75))
    assert ended.tolist() == [True, True, True, False]
    expected = torch.tensor([[.5,0,.5,0], [0,1/3,1/3,1/3], [.25]*4])
    torch.testing.assert_close(shares[:3], expected)
    utility = train.GPUUtilityTable()
    torch.testing.assert_close(utility.u01_from_scores(boards, 75, 3)[:3], expected)
    assert utility.u01_from_scores(boards[:1], 75, 1)[0, 1] > 0
    # Of 8 equally likely arm swaps exactly 3 have difference >= observed (1 - .5 + .25).
    res = paired_result(torch.tensor([1.,0,.25]), torch.tensor([0,.5,0]))
    assert res["p"] == 3/8 and res["delta_win_rate"] == .25


def test_rules_row_and_value_guard():
    device = torch.device("cpu")
    raw = (ROOT / "models/play.ihbn").read_bytes()
    source = train.frozen_ihbn(raw, device)
    learner = train.PlayNetGPU(arch="v3")
    learner.load_from_ihbn(raw)
    row = train.obs_mod.GLOBAL_BASE + train.obs_mod.GLOBAL_OFFSETS[50]
    assert not torch.equal(learner.bag.weight[row], learner.bag.weight[row+2])
    train.initialize_rules_row(learner.bag.weight, train.obs_mod.GLOBAL_BASE, source.ihbn_rules_id, 3)
    migrated = train.frozen_ihbn(learner.export_ihbn(3), device)
    cards, dirs, scores = deal_hands_gpu(8, device)
    state = apply_passes_gpu(cards, dirs, None, scores, rules_id=3)
    d, sp, t, _ = train.encode_play_obs_gpu(state)
    pol, val = migrated(d, sp, t)
    ref_pol, ref_val = source(d, train.sparse_for_rules_id(sp, 2, 3), t)
    torch.testing.assert_close(pol, ref_pol)
    torch.testing.assert_close(val, ref_val)
    margin = train.TrainConfig().value_gate_margin
    assert train.value_gate_result(.03226, .03226, margin)["passed"]
    assert not train.value_gate_result(.03266, .03226, margin)["passed"]
    assert not train.value_gate_result(float("nan"), .03226, margin)["passed"]


def test_gibbs_gradients():
    torch.manual_seed(17)
    cards, dirs, scores = deal_hands_gpu(6, torch.device("cpu"))
    state = apply_passes_gpu(cards, dirs, None, scores, rules_id=3)
    for ply in range(52):
        if ply in (4, 33, 42, 51):
            *_, owner, domains = encode_rollout_step_gpu(state)
            logits = torch.randn(6, 52, 3, requires_grad=True)
            with torch.no_grad():
                _, info = exact_dp_belief_loss_gpu(logits, owner, domains)
                marg = info["marginals"]
                free = marg.sum(2) > 0
                count = free.sum(1).clamp_min(1)
                gradient = (marg - F.one_hot(owner.long().clamp_min(0), 3)) * free[:, :, None]
            nll = exact_ply_nll(logits, owner, domains, ply)
            torch.testing.assert_close(nll, info["joint_nll"] / count, rtol=2e-5, atol=2e-5)
            nll.sum().backward()
            torch.testing.assert_close(logits.grad, gradient / count[:, None, None], rtol=3e-5, atol=2e-5)
        step_gpu(state, legal_mask_gpu(state).float().multinomial(1).flatten())


def run_smoke(out):
    v6 = out / "v6.ihbn"
    v6.write_bytes(subprocess.check_output(
        ["git", "show", "c27e89dbe51bb315e306e11e0e60e7ed7d67df4d:models/play.ihbn"], cwd=ROOT))
    if path := os.environ.get("IRONHEART_V7_PLAY"):
        champion = Path(path)
    else:
        net = train.PlayNetGPU(arch="v3")
        net.load_from_ihbn(v6)
        champion = out / "fixture.ihbn"
        champion.write_bytes(net.export_ihbn(3))
    cfg = train.TrainConfig(
        out_dir=str(out / "run"), warm_start_dir=str(ROOT / "models"), v7_anchor_path=str(champion),
        v6_anchor_path=str(v6),
        iters=3, batch_games=32, minibatch_size=208, ppo_epochs=1, oracle_warmup_iters=1,
        qat_frac=.25, search_every=2, p_search=.12, search_worlds=2, search_m=4,
        pass_every=1, pass_worlds=8, pass_deals=8, pass_candidates=4, pass_shrinkage=True,
        value_coef=.14, value_event_coef=.75, exact_belief_every=1, belief_gate_rows=32,
        league_self_frac=.55, league_hist_frac=.15, league_champ_frac=.10, league_human_frac=.12,
        eval_games=24, eval_every=1, belief_eval_rows=16, gate_games=2, gate_every=1,
    )
    graphs = {"inference": 0, "update": 0}

    def counting_backend(role):
        def trace(graph, inputs):
            graphs[role] += 1
            return graph.forward
        return trace

    # Capture complete CPU Dynamo graphs. The production backend uses CUDA Inductor.
    policy = torch.compile(train._learner_policy, backend=counting_backend("inference"), dynamic=True, fullgraph=True)
    update = torch.compile(train._play_update, backend=counting_backend("update"), dynamic=False, fullgraph=True)
    # Inject the historical value regression. A play gate must stop before any match
    # comparison or write, even if its policy would otherwise win all comparisons.
    with (patch.object(train, "_learner_policy", policy), patch.object(train, "_play_update", update),
          patch.object(train, "fixed_value_brier", side_effect=[.03226, .03266])):
        summary = train.run_training(cfg, device_str="cpu")
    assert all(1 <= n < 8 for n in graphs.values()), graphs
    assert summary["anchor_sha256"]["v7"] == hashlib.sha256(champion.read_bytes()).hexdigest()
    rows = [json.loads(s) for s in (Path(cfg.out_dir) / "metrics.jsonl").read_text().splitlines()]
    assert [r["qat"] for r in rows] == [False, False, True]
    play_gate = rows[0]["match_gate"]
    assert not play_gate["promoted"] and set(play_gate["evidence"]) == {"fixed_value", "export_drift"}
    assert math.isfinite(play_gate["evidence"]["export_drift"]["value_logit_mae"])
    assert not play_gate["evidence"]["fixed_value"]["checks"]["v6"]["passed"]
    assert not (Path(cfg.out_dir) / "play_best.ihbn").exists()
    assert rows[1]["search_rows"] > 0
    for r in rows:
        for k in ("val", "pol", "orc", "bel", "bel_exact_train_nll", "bel_gate_dp_nll",
                  "pass_loss", "val_event_brier", "anchor_kl", "exit"):
            assert math.isfinite(r[k]), (k, r[k])
        assert r["val_eval_n"] == cfg.eval_games
        assert 0 <= r["val_u01_brier"] <= r["val_mae"] <= 1
    for head, arch in (("play", ihbn.ARCH_ID_PLAY_V3), ("pass", 0x10003), ("belief", 0x10001)):
        model = ihbn.read_ihbn(Path(summary["exported"][head]).read_bytes())
        assert (model["rules_id"], model["arch_id"]) == (3, arch)
    print("CPU Dynamo captured graphs", graphs)
    print("Held-out (MSE, MAE)", [(r["val_u01_brier"], r["val_mae"]) for r in rows])
    return summary["exported"]


def test_v8_cpu_smoke():
    parent = ROOT / "ml/checkpoints"
    parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        exports = run_smoke(Path(tmp))
        # Exercise the compiled Rust loaders that the Chrome extension calls.
        subprocess.run(["node", "-e", """
            const fs = require('node:fs');
            (async () => {
                const [wasm, ...models] = process.argv.slice(1);
                const {instance} = await WebAssembly.instantiate(fs.readFileSync(wasm));
                const e = instance.exports;
                for (const [i, kind] of ['play', 'pass', 'belief'].entries()) {
                    const bytes = fs.readFileSync(models[i]);
                    const ptr = e.ironheart_alloc(bytes.length);
                    new Uint8Array(e.memory.buffer, ptr, bytes.length).set(bytes);
                    const len = e['ironheart_load_' + kind + '_model'](ptr, bytes.length);
                    const result = JSON.parse(Buffer.from(e.memory.buffer, e.ironheart_result_ptr(), len).toString());
                    if (!result.ok) throw Error(JSON.stringify(result));
                    console.log('Rust loaded', kind, JSON.stringify(result));
                    e.ironheart_free(ptr, bytes.length);
                }
            })().catch(err => { console.error(err); process.exitCode = 1; });
        """, str(ROOT / "extension/wasm/ironheart.wasm"), *(exports[k] for k in ("play", "pass", "belief"))], check=True)


if __name__ == "__main__":
    torch.set_num_threads(1)
    test_shared_first_and_exact_test()
    test_rules_row_and_value_guard()
    test_gibbs_gradients()
    test_v8_cpu_smoke()
