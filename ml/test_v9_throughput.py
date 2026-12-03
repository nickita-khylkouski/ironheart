"""Focused regression checks for mutable QAT weights and overlapped checkpoint commits."""
import tempfile
import threading
from pathlib import Path
from unittest.mock import patch

import torch

import gpu_train as train


def test_qat_cache_refresh():
    net = train.PlayNetGPU(arch="v3")
    net.qat = True
    inputs = (torch.rand(32, 208).round(), torch.randint(1500, (32, 106)), torch.rand(32, 52, 24))
    graphs = {"policy": 0, "update": 0}

    def backend(role):
        def count(graph, inputs):
            graphs[role] += 1
            return graph.forward
        return count

    infer = torch.compile(train._learner_policy, dynamic=True, fullgraph=True, backend=backend("policy"))
    update = torch.compile(train._play_update, dynamic=False, fullgraph=True, backend=backend("update"))
    optimizer = torch.optim.SGD(net.parameters(), lr=.01)
    for cycle in range(5):
        for batch in (32, 8):
            x = tuple(z[:batch] for z in inputs)
            with torch.no_grad():
                eager = train._learner_policy(net, *x)
            with train.cached_play_qat(net):
                torch.testing.assert_close(infer(net, *x), eager, rtol=0, atol=0)
                assert not torch.is_grad_enabled()
        assert not hasattr(net.bag.weight, "ihbn_q")
        optimizer.zero_grad(set_to_none=True)
        _, value, _ = update(net, *inputs, False)
        value.square().mean().backward()
        assert net.bag.weight.grad.abs().max() > 0
        optimizer.step()
        if cycle == 0:
            warm = graphs.copy()
        assert graphs == warm, (warm, graphs)
    print("QAT cold captures", warm, "additional graphs over four optimizer updates", 0)


def test_step_graphs():
    captures = []
    def count(graph, inputs):
        captures.append(graph)
        return graph.forward
    core = torch.compile(train._step_core, dynamic=False, fullgraph=True, backend=count)
    device = torch.device("cpu")
    for hand, target in enumerate((75, 100, 150, 75)):
        cards, directions, scores = train.deal_hands_gpu(16, device, rules_id=3, target_score=target)
        state = train.apply_passes_gpu(cards, directions, None, scores, rules_id=3, target_score=target)
        reference = state.clone()
        for _ in range(52):
            action = train.legal_mask_gpu(reference).long().argmax(1)
            train.step_gpu(reference, action)
            with torch.no_grad():
                train.step_gpu(state, action, core=core)
            assert torch.equal(train.legal_mask_gpu(reference), train.legal_mask_gpu(state))
        torch.testing.assert_close(state.hand_points, reference.hand_points)
        if hand == 0:
            warm = len(captures)
        assert len(captures) == warm
    passes = train.PassNetGPU()
    cfg = train.TrainConfig(batch_games=16, pass_deals=2, pass_candidates=4, pass_worlds=2)
    train.train_pass_dmc_step(passes, train.PlayNetGPU(), train.GPUUtilityTable(),
                              torch.optim.AdamW(passes.parameters()), cfg, device, step_core=core)
    assert len(captures) == warm
    print("Step cold captures", warm, "additional graphs over 156 rollout and 52 DMC plies", 0)


def check_commit_lifecycle(inject_failure):
    # Block the first periodic commit until the next rollout starts. A sync
    # commit would deadlock here. Every callback reads a real atomic checkpoint.
    folder = Path(__file__).resolve().parent / "checkpoints"
    folder.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        cfg = train.TrainConfig(out_dir=tmp, iters=3, batch_games=8, minibatch_size=416,
            compile_models=False, warm_start_dir="", ppo_epochs=1, search_every=0,
            pass_every=0, gate_every=0, exact_belief_every=0, belief_eval_rows=0,
            hist_snapshot_every=1, hist_pool_size=2,
            eval_every=1, eval_games=4, ckpt_every=25, ckpt_minutes=0)
        entered, release = threading.Event(), threading.Event()
        checkpoints = []
        def commit():
            path = Path(tmp) / "checkpoint_latest.pt"
            checkpoint = torch.load(path, map_location="cpu", weights_only=False)
            iteration = checkpoint["iter"]
            checkpoints.append(iteration)
            if iteration == 3:
                assert len(checkpoint["hist_pool"]) == 2
                assert torch.equal(checkpoint["hist_pool"][-1]["policy.weight"],
                                   checkpoint["models"]["play"]["policy.weight"])
            if iteration == 1 and not entered.is_set():
                entered.set()
                assert release.wait(timeout=15)
                if inject_failure:
                    raise OSError("injected upload error")
        original = train.collect_selfplay_rollout
        calls = 0
        def rollout(*args, **kwargs):
            nonlocal calls
            calls += 1
            if calls == 2:
                assert entered.wait(timeout=15)
                release.set()
            return original(*args, **kwargs)
        try:
            with patch.object(train, "collect_selfplay_rollout", rollout):
                summary = train.run_training(cfg, device_str="cpu", commit_fn=commit, background_commits=True)
        except OSError as exc:
            assert inject_failure and str(exc) == "injected upload error"
        else:
            assert not inject_failure and summary["last_iter"] == 3
            assert checkpoints == [0, 1, 3], checkpoints
        finally:
            release.set()
        print("Commit lifecycle", "failure propagated" if inject_failure else "completed", checkpoints)


def test_commit_overlap():
    check_commit_lifecycle(False)


def test_commit_failure():
    check_commit_lifecycle(True)


if __name__ == "__main__":
    torch.set_num_threads(2)
    torch.manual_seed(117)
    test_qat_cache_refresh()
    test_step_graphs()
    test_commit_overlap()
    test_commit_failure()
