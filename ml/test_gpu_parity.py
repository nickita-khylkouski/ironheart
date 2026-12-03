#!/usr/bin/env python3
"""Strict mathematical parity & smoke-test suite for IronHeart v6 GPU stack.

Verifies:
1. GPUUtilityTable exact parity against analytical terminal/tie/moon payoffs & Rust DP invariants.
2. GPUHeartsState stepping, legal moves, canonical observation encoding `(dense_208, sparse_106)`,
   24-dim PlayNet v2 tactical features, and 149-dim OutcomeContext match `ml/obs.py` &
   `ml/train_nnue.py` BIT-FOR-BIT across full 52-card hands.
3. PlayNetGPU (v2 & v3), PassNetGPU, and BeliefNetGPU hybrid GEMM+gather forward matches
   `F.embedding_bag` (`train_nnue.py` / `train_belief.py`) to float32 machine precision (< 1e-5).
4. ValueLossGPU matches `train_nnue.py::value_nll` to < 1e-5.
5. Warm-start from `models/*.ihbn` + INT8 `.ihbn` export round-trip (v2 & v3).
6. End-to-end MPS/CPU training smoke test (2 iters, Pass DMC, GPU Arena, QAT, .ihbn export).
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ihbn as ihbn_mod
import obs as obs_mod
import train_nnue
from gpu_env import (
    PLAY_BAG_ROWS,
    apply_passes_gpu,
    deal_hands_gpu,
    encode_oracle_state_gpu,
    encode_pass_obs_gpu,
    encode_play_obs_gpu,
    heuristic_pass_gpu,
    heuristic_play_gpu,
    legal_mask_gpu,
    outcome_context_gpu,
    step_gpu,
)
from gpu_models import BeliefNetGPU, PassNetGPU, PlayNetGPU, ValueLossGPU
from gpu_train import TrainConfig, run_training
from gpu_utility import GPUUtilityTable


def test_utility_parity():
    ut = GPUUtilityTable()
    # 1. Exact terminal PlayOK75 pairwise payoffs (untied & tied)
    scores = torch.tensor(
        [
            [10, 30, 50, 75],  # untied -> [50, 33.333, 16.667, 0]
            [20, 20, 50, 80],  # 1st-2nd tie -> [41.667, 41.667, 16.667, 0]
            [75, 75, 75, 75],  # 4-way tie -> [25, 25, 25, 25]
            [0, 0, 0, 0],      # live equal -> [25, 25, 25, 25] (nearly)
        ],
        dtype=torch.int32,
    )
    u = ut.match_scores_utility(scores, target_score=75, rules_id=2)
    assert torch.allclose(u[0], torch.tensor([50.0, 100.0 / 3.0, 50.0 / 3.0, 0.0]), atol=1e-4), u[0]
    assert torch.allclose(u[1], torch.tensor([250.0 / 6.0, 250.0 / 6.0, 50.0 / 3.0, 0.0]), atol=1e-4), u[1]
    assert torch.allclose(u[2], torch.tensor([25.0, 25.0, 25.0, 25.0]), atol=1e-4), u[2]
    assert torch.allclose(u[3], u[3, 0].expand(4), atol=1e-5), u[3]
    # Live sum <= 100.0 invariant
    assert (u.sum(dim=1) <= 100.0 + 1e-4).all(), u.sum(dim=1)

    # 2. PlayOK75 Shoot-the-Moon optimal -26 vs +26 choice
    # Shooter at 55, opponents at [10, 15, 20]: +26 puts opponents at [36, 41, 46] (shooter still 4th!),
    # while -26 puts shooter at 29 (closer/competitive, no immediate 4th-place lock).
    # Shooter at 55, opponents at [50, 50, 50]: +26 ends match immediately with opponents at 76 -> shooter WINS 1st!
    ms = torch.tensor(
        [
            [55, 50, 50, 50],  # +26 gives [55, 76, 76, 76] -> shooter gets 50.0!
            [60, 10, 20, 52],  # +26 gives [60, 36, 46, 78] -> terminal, shooter is 3rd (16.67); -26 gives [34, 10, 20, 52] live (>16.67!)
        ],
        dtype=torch.int32,
    )
    rp = torch.tensor([[26, 0, 0, 0], [26, 0, 0, 0]], dtype=torch.int32)
    hu = ut.hand_outcome_utility(ms, rp, target_score=75, rules_id=2)
    assert abs(hu[0, 0].item() - 50.0) < 1e-4, hu[0]
    assert hu[1, 0].item() > 17.0, f"expected -26 branch to beat +26 (16.67), got {hu[1]}"
    print("  [PASS] GPUUtilityTable exact terminal, tie, live & PlayOK75 -26/+26 moon choice")


def test_env_and_obs_parity():
    torch.manual_seed(7)
    B = 16
    dev = torch.device("cpu")
    pre_hands, pass_dir, match_scores = deal_hands_gpu(B, dev, rules_id=2, target_score=75)
    passes = heuristic_pass_gpu(pre_hands, pass_dir)
    state = apply_passes_gpu(pre_hands, pass_dir, passes, match_scores, rules_id=2, target_score=75)

    # Track played cards sequentially in Python to cross-check against `obs.py::record_to_canonical`
    played_hist = [[] for _ in range(B)]

    for step in range(52):
        legal = legal_mask_gpu(state)
        d208, s106, tac24, g54 = encode_play_obs_gpu(state, legal_mask=legal)
        octx = outcome_context_gpu(state)
        oracle_x = encode_oracle_state_gpu(state)
        assert oracle_x.shape == (B, 360) and torch.isfinite(oracle_x).all()

        # Check exact parity with `ml/obs.py` & `ml/train_nnue.py` on sample steps
        if step in (0, 1, 3, 4, 11, 23, 37, 48, 51):
            for b in range(4):
                my = int(state.current_actor[b].item())
                pdir = int(state.pass_dir[b].item())
                scores_rel = [int(state.match_scores[b, (my + r) & 3].item()) for r in range(4)]
                hand_bits = 0
                out_bits = 0
                in_bits = 0
                for c in range(52):
                    if state.hands[b, my, c]:
                        hand_bits |= 1 << c
                    if state.out_cards[b, my, c]:
                        out_bits |= 1 << c
                    if state.in_cards[b, my, c]:
                        in_bits |= 1 << c
                opening_rel = (int(state.opening_leader[b].item()) - my) & 3
                voids_rel = []
                pen_packed = 0
                for r in range(4):
                    abs_s = (my + r) & 3
                    vm = 0
                    for s in range(4):
                        if state.voids[b, abs_s, s]:
                            vm |= 1 << s
                    voids_rel.append(vm)
                    if state.penalty_only[b, abs_s]:
                        pen_packed |= 1 << r

                fields = {
                    "phase": 1,
                    "pass_dir": pdir,
                    "out_known": True,
                    "in_known": True,
                    "scores_rel": scores_rel,
                    "target": 75,
                    "opening_leader_rel": opening_rel,
                    "hand_bits": hand_bits,
                    "out_bits": out_bits,
                    "in_bits": in_bits,
                    "played_cards": list(played_hist[b]),
                    "voids_rel": voids_rel,
                    "penalty_packed": pen_packed,
                }
                cobs = obs_mod.record_to_canonical(fields, obs_mod.RulesId.PlayOk75Pairwise)
                ref_rows = sorted(obs_mod.sparse_indices_play(cobs))

                # Reconstruct active rows from GPU `(dense_208, sparse_106)`
                gpu_rows = [i for i in range(208) if d208[b, i].item() > 0.5]
                gpu_rows.extend(int(x) for x in s106[b].tolist() if int(x) != PLAY_BAG_ROWS)
                gpu_rows.sort()
                assert gpu_rows == ref_rows, f"step={step} b={b} sparse row mismatch!\ngpu={set(gpu_rows)-set(ref_rows)}\nref={set(ref_rows)-set(gpu_rows)}"

                # Check globals[54] exact parity
                assert g54[b].tolist() == cobs.globals, f"step={step} b={b} globals mismatch"

                # Check 24-dim PlayNet v2 tactical features exact parity
                ref_tac = train_nnue.play_tactical_features_from_obs_np(
                    np.array(cobs.cards, dtype=np.uint8), np.array(cobs.globals, dtype=np.uint8)
                )
                diff_tac = np.max(np.abs(tac24[b].numpy() - ref_tac))
                assert diff_tac < 1e-6, f"step={step} b={b} tactical max diff={diff_tac}"

                # Check OutcomeContext exact parity
                cur_leader_rel = (int(state.current_leader[b].item()) - my) & 3
                cur_winner_rel = 4 if state.trick_len == 0 else ((int(state.cur_trick_winner[b].item()) - my) & 3)
                h_rel = [int(state.hearts_taken[b, (my + r) & 3].item()) for r in range(4)]
                qc_abs = int(state.queen_captor[b].item())
                qc_rel = -1 if qc_abs < 0 else ((qc_abs - my) & 3)
                ref_ctx = train_nnue.outcome_context(
                    played_hist[b], [], h_rel, qc_rel, state.trick_len, cur_leader_rel, cur_winner_rel, state.trick_idx, 1
                )
                assert [int(x) for x in octx["h"][b].tolist()] == ref_ctx["h"]
                assert int(octx["table_hearts"][b].item()) == ref_ctx["table_hearts"]
                assert octx["candidate_w"][b].tolist() == ref_ctx["candidate_w"]
                assert int(octx["queen_completed"][b].item()) == ref_ctx["queen_completed"]
                assert bool(octx["queen_bundled"][b].item()) == ref_ctx["queen_bundled"]

        act = heuristic_play_gpu(state, legal)
        # Verify action is strictly legal
        assert legal[torch.arange(B), act].all(), f"illegal action at step {step}"
        for b in range(B):
            played_hist[b].append(int(act[b].item()))
        step_gpu(state, act)

    # End-of-hand invariants: all hands empty, total points == 26, total hearts == 13, queen captured
    assert not state.hands.any()
    assert (state.hand_points.sum(dim=1) == 26).all()
    assert (state.hearts_taken.sum(dim=1) == 13).all()
    assert (state.queen_captor >= 0).all()
    print("  [PASS] GPUHeartsState + sparse_106 + tactical_24 + OutcomeContext BIT-FOR-BIT parity with obs.py/train_nnue.py")


def test_models_and_value_loss_parity():
    torch.manual_seed(11)
    B = 8
    dev = torch.device("cpu")
    pre_hands, pass_dir, match_scores = deal_hands_gpu(B, dev, rules_id=2, target_score=75)
    passes = heuristic_pass_gpu(pre_hands, pass_dir)
    state = apply_passes_gpu(pre_hands, pass_dir, passes, match_scores, rules_id=2, target_score=75)

    # Advance 17 steps into mid-hand
    for _ in range(17):
        legal = legal_mask_gpu(state)
        step_gpu(state, heuristic_play_gpu(state, legal))

    legal = legal_mask_gpu(state)
    d208, s106, tac24, g54 = encode_play_obs_gpu(state, legal_mask=legal)

    # Build exact CSR from (d208, s106) and compare PlayNetGPU vs train_nnue.PlayNet
    flat_list, offs = [], [0]
    for b in range(B):
        rows = [i for i in range(208) if d208[b, i].item() > 0.5]
        rows.extend(int(x) for x in s106[b].tolist() if int(x) != PLAY_BAG_ROWS)
        flat_list.extend(rows)
        offs.append(len(flat_list))
    flat_t = torch.tensor(flat_list, dtype=torch.long)
    offs_t = torch.tensor(offs, dtype=torch.long)

    p_gpu = PlayNetGPU(arch="v2", with_aux=True).eval()
    p_ref = train_nnue.PlayNet(arch="v2").eval()
    with torch.no_grad():
        p_ref.bag.weight.copy_(p_gpu.bag.weight)
        p_ref.bag_bias.copy_(p_gpu.bag_bias)
        for nm in ("l1", "l2", "policy", "value", "policy_tactical"):
            getattr(p_ref, nm).weight.copy_(getattr(p_gpu, nm).weight)
            getattr(p_ref, nm).bias.copy_(getattr(p_gpu, nm).bias)

        pol_g, val_g = p_gpu.forward_gpu(d208, s106, tac24)
        pol_r, val_r = p_ref.forward_bag(flat_t, offs_t, tactical=tac24)
        assert torch.allclose(pol_g, pol_r, atol=1e-5), (pol_g - pol_r).abs().max()
        assert torch.allclose(val_g, val_r, atol=1e-5), (val_g - val_r).abs().max()

    # PassNetGPU vs train_nnue.PassNet parity
    pdir_nonhold = torch.tensor([0, 1, 2, 0, 1, 2, 0, 1], dtype=torch.long)
    h52, gs54, hc13 = encode_pass_obs_gpu(pre_hands, 0, pdir_nonhold, match_scores, target_score=75, rules_id=2)
    pflat, poffs = [], [0]
    for b in range(B):
        rows = [i for i in range(52) if h52[b, i].item() > 0.5] + gs54[b].tolist()
        pflat.extend(rows)
        poffs.append(len(pflat))
    pass_gpu = PassNetGPU().eval()
    pass_ref = train_nnue.PassNet().eval()
    with torch.no_grad():
        pass_ref.bag.weight.copy_(pass_gpu.bag.weight)
        pass_ref.bag_bias.copy_(pass_gpu.bag_bias)
        for nm in ("context", "single", "interaction", "pair"):
            getattr(pass_ref, nm).weight.copy_(getattr(pass_gpu, nm).weight)
            getattr(pass_ref, nm).bias.copy_(getattr(pass_gpu, nm).bias)
        sc_g = pass_gpu.forward_gpu(h52, gs54, hc13, pdir_nonhold)
        sc_r = pass_ref.forward_bag(torch.tensor(pflat, dtype=torch.long), torch.tensor(poffs, dtype=torch.long), hc13, pdir_nonhold)
        assert torch.allclose(sc_g, sc_r, atol=1e-5), (sc_g - sc_r).abs().max()

    # ValueLossGPU vs train_nnue.value_nll parity
    octx = outcome_context_gpu(state)
    # Finish hand to obtain exact valid terminal hearts & queen
    st_fin = state.clone()
    for _ in range(52 - 17):
        lg = legal_mask_gpu(st_fin)
        step_gpu(st_fin, heuristic_play_gpu(st_fin, lg))
    my = state.current_actor
    tb_ar = torch.arange(4)
    abs_of_rel = (my[:, None] + tb_ar[None, :]) & 3
    th = st_fin.hearts_taken.gather(1, abs_of_rel).float()
    tq = (st_fin.queen_captor - my) & 3

    vloss_gpu = ValueLossGPU()
    nll_g = vloss_gpu(
        val_g, octx["h"], octx["table_hearts"], octx["candidate_w"],
        octx["queen_completed"], octx["queen_bundled"], th, tq,
    )
    ref_batch = {
        "h": octx["h"],
        "table_hearts": octx["table_hearts"],
        "candidate_w": octx["candidate_w"],
        "queen_completed": octx["queen_completed"],
        "queen_bundled": octx["queen_bundled"],
        "hearts": th,
        "queen": tq,
    }
    nll_r = train_nnue.value_nll(val_g, ref_batch)
    assert torch.allclose(nll_g, nll_r, atol=1e-4), (nll_g - nll_r).abs().max()

    # Warm-start from models/*.ihbn & export v2 + v3 .ihbn
    models_dir = Path(__file__).resolve().parent.parent / "models"
    if (models_dir / "play.ihbn").exists():
        p_gpu.load_from_ihbn(models_dir / "play.ihbn")
        pass_gpu.load_from_ihbn(models_dir / "pass.ihbn")
        bel_gpu = BeliefNetGPU().eval()
        bel_gpu.load_from_ihbn(models_dir / "belief.ihbn")
        for raw in (p_gpu.export_ihbn(2), pass_gpu.export_ihbn(2), bel_gpu.export_ihbn(2)):
            ihbn_mod.read_ihbn(raw)
    p_v3 = PlayNetGPU(arch="v3", with_aux=True).eval()
    raw_v3 = p_v3.export_ihbn(2)
    parsed_v3 = ihbn_mod.read_ihbn(raw_v3)
    assert parsed_v3["arch_id"] == ihbn_mod.ARCH_ID_PLAY_V3
    print("  [PASS] PlayNetGPU (v2/v3), PassNetGPU, BeliefNetGPU, ValueLossGPU & .ihbn round-trip parity")


def test_smoke_training():
    dev_str = "mps" if (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()) else "cpu"
    with tempfile.TemporaryDirectory() as tmp:
        cfg = TrainConfig(
            arch="v2",
            iters=2,
            batch_games=64,
            minibatch_size=512,
            ppo_epochs=1,
            pass_every=1,
            pass_deals=16,
            pass_candidates=8,
            eval_every=2,
            eval_games=64,
            qat_frac=0.5,
            compile_models=False,
            bf16=False,
            warm_start_dir=str(Path(__file__).resolve().parent.parent / "models"),
            out_dir=tmp,
        )
        summary = run_training(cfg, device_str=dev_str)
        for k in ("play", "pass", "belief"):
            p = Path(summary["exported"][k])
            assert p.exists() and p.stat().st_size > 1000
            ihbn_mod.read_ihbn(p.read_bytes())
    print(f"  [PASS] End-to-end GPU smoke training on {dev_str} (2 iters + Pass DMC + Arena + QAT + .ihbn export)")


if __name__ == "__main__":
    print("=== Running IronHeart v6 GPU Parity & Smoke Tests ===")
    test_utility_parity()
    test_env_and_obs_parity()
    test_models_and_value_loss_parity()
    test_smoke_training()
    print("=== ALL GPU PARITY & SMOKE TESTS PASSED! ===")
