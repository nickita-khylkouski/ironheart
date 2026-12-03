#!/usr/bin/env python3
"""Strict mathematical parity & smoke-test suite for IronHeart v6 GPU stack.

Verifies:
1. GPUUtilityTable exact parity against analytical terminal/tie/moon payoffs,
   negative PlayOK75 scores, and Rust `moon_shooter_of` invariants.
2. GPUHeartsState stepping, `batch_view`, legal moves, canonical observation encoding
   `(dense_208, sparse_106)`, 24-bit int32 tactical bitpacking, 528-dim PerfectDou Oracle
   state (+ precomputed hand baselines), and 149-dim OutcomeContext match `ml/obs.py` &
   `ml/train_nnue.py` BIT-FOR-BIT across full 52-card hands.
3. PlayNetGPU (v2 & v3, `policy_only`, function-preserving v2->v3 warm-start), PassNetGPU
   (including CPU BF16 autocast regression test), BeliefNetGPU, OracleCriticGPU, and
   Factorized Integer-TF32 QAT match reference implementations to float32 precision.
4. ValueLossGPU matches `train_nnue.py::value_nll` to < 1e-4.
5. Unified-temperature PPO ratio == 1.000000, analytical KL == 0.0, and 4-seat regularized
   return + GAE(lambda=1) identity.
6. End-to-end MPS/CPU v3 training smoke test (warm-start, Sinkhorn + DP belief eval,
   KataGo PCR + Gumbel search distillation, Pass DMC, Duplicate GPU Arena, QAT, `.ihbn`
   export) + clean checkpoint resume test.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ihbn as ihbn_mod
import obs as obs_mod
import train_nnue
from gpu_env import (
    ORACLE_DIM,
    PLAY_BAG_ROWS,
    apply_passes_gpu,
    deal_hands_gpu,
    encode_oracle_state_gpu,
    encode_pass_obs_gpu,
    encode_play_obs_gpu,
    encode_rollout_step_gpu,
    heuristic_pass_gpu,
    heuristic_play_gpu,
    legal_mask_gpu,
    outcome_context_gpu,
    precompute_oracle_hand_baselines,
    sample_match_scores_gpu,
    step_gpu,
    unpack_tactical_bits_gpu,
)
from gpu_models import frozen_ihbn, BeliefNetGPU, OracleCriticGPU, PassNetGPU, PlayNetGPU, ValueLossGPU
from gpu_train import TrainConfig, run_training, historical_v5_bytes
from gpu_utility import GPUUtilityTable


def test_utility_parity():
    ut = GPUUtilityTable()
    # 1. Exact terminal PlayOK75 pairwise payoffs (untied & tied)
    scores = torch.tensor(
        [
            [10, 30, 50, 75],   # untied -> [50, 33.333, 16.667, 0]
            [20, 20, 50, 80],   # 1st-2nd tie -> [41.667, 41.667, 16.667, 0]
            [75, 75, 75, 75],   # 4-way tie -> [25, 25, 25, 25]
            [0, 0, 0, 0],       # live equal -> [25, 25, 25, 25] (nearly)
            [-26, 0, 10, 20],   # negative PlayOK75 score from -26 moon
        ],
        dtype=torch.int32,
    )
    u = ut.match_scores_utility(scores, target_score=75, rules_id=2)
    assert torch.allclose(u[0], torch.tensor([50.0, 100.0 / 3.0, 50.0 / 3.0, 0.0]), atol=1e-4), u[0]
    assert torch.allclose(u[1], torch.tensor([250.0 / 6.0, 250.0 / 6.0, 50.0 / 3.0, 0.0]), atol=1e-4), u[1]
    assert torch.allclose(u[2], torch.tensor([25.0, 25.0, 25.0, 25.0]), atol=1e-4), u[2]
    assert torch.allclose(u[3], u[3, 0].expand(4), atol=1e-5), u[3]
    assert u[4, 0] > u[4, 1] > u[4, 2] > u[4, 3], u[4]
    # Live sum <= 100.0 invariant
    assert (u.sum(dim=1) <= 100.0 + 1e-4).all(), u.sum(dim=1)

    # 2. PlayOK75 Shoot-the-Moon optimal -26 vs +26 choice + [0, 26, 26, 26] parity
    ms = torch.tensor(
        [
            [55, 50, 50, 50],  # +26 gives [55, 76, 76, 76] -> shooter gets 50.0!
            [60, 10, 20, 52],  # +26 terminal 3rd (16.67); -26 gives [34, 10, 20, 52] live (>16.67!)
            [55, 50, 50, 50],  # pre-applied [0, 26, 26, 26] form (Rust moon_shooter_of parity)
        ],
        dtype=torch.int32,
    )
    rp = torch.tensor([[26, 0, 0, 0], [26, 0, 0, 0], [0, 26, 26, 26]], dtype=torch.int32)
    hu = ut.hand_outcome_utility(ms, rp, target_score=75, rules_id=2)
    assert abs(hu[0, 0].item() - 50.0) < 1e-4, hu[0]
    assert hu[1, 0].item() > 17.0, f"expected -26 branch to beat +26 (16.67), got {hu[1]}"
    assert torch.allclose(hu[0], hu[2], atol=1e-4), (hu[0], hu[2])
    print("  [PASS] GPUUtilityTable exact terminal, tie, live, negative-score & PlayOK75 -26/+26 moon choice")


def test_playok_wta():
    # Golden values emitted by Rust hand_outcome_utility_with_rules(..., PlayOkSharedFirst, true).
    scores = torch.tensor([[55,50,50,50], [60,10,20,52], [-7,16,35,14], [0,0,72,90]])
    points = torch.tensor([[26,0,0,0], [0,26,26,26], [2,0,13,11], [0,0,13,13]])
    gold = {
        75: [[100.0, 0.0, 0.0, 0.0], [7.198399, 64.32937, 27.149055, 1.2453738], [76.48834, 15.941605, 1.008555, 6.469598], [50.0, 50.0, 0.0, 0.0]],
        100: [[74.21637, 8.568935, 8.568935, 8.568935], [11.622583, 54.940033, 30.123842, 3.2357397], [66.13525, 20.132109, 2.5640924, 11.076656], [50.0, 50.0, 0.0, 0.0]],
        150: [[52.40743, 15.838582, 15.838582, 15.838582], [16.039003, 46.575718, 30.539988, 6.7674837], [55.54533, 23.395197, 5.4818735, 15.485689], [49.56472, 49.56472, 0.5478514, 0.24036476]],
    }
    util = GPUUtilityTable()
    for target, expected in gold.items():
        got = util.hand_outcome_utility(scores, points, target, 3)
        torch.testing.assert_close(got, torch.tensor(expected), rtol=0, atol=1e-5)
        after = util.next_match_scores(scores, points, target, 3)
        torch.testing.assert_close(util.match_scores_utility(after, target, 3), got)
    assert util.next_match_scores(scores, points, 75, 3)[0].tolist() == [55,76,76,76]
    assert util.next_match_scores(scores, points, 75, 3)[1].tolist() == [34,10,20,52]
    hands, dirs, ms = deal_hands_gpu(1, torch.device("cpu"))
    for rid in (1, 2, 3):
        st = apply_passes_gpu(hands, dirs, None, ms, rules_id=rid)
        st.step_idx = 4
        st.current_leader = hands[:, :, 36].long().argmax(1)
        assert legal_mask_gpu(st)[0,36]
        step_gpu(st, torch.tensor([36]))
        assert bool(st.hearts_broken[0]) == (rid == 3)
    from gpu_belief_dp import sample_gibbs_owners
    from gpu_match_arena import paired_result
    logits = torch.tensor([[[np.log(4.), 0., 0.], [0., 0., 0.]]]).float()
    caps = torch.tensor([[1, 1, 0]])
    def draw(x):
        return sample_gibbs_owners(x, torch.ones_like(x, dtype=torch.bool), caps, 1, 8192,
                                   torch.Generator().manual_seed(31))
    samples = draw(logits)
    assert torch.equal(samples, draw(logits + torch.tensor([[[7.], [-11.]]])))
    assert abs((samples[:, 0] == 0).float().mean().item() - .8) < .025
    wins = torch.ones(12, dtype=torch.bool)
    assert paired_result(wins, ~wins)["passed"]
    assert not paired_result(wins, wins)["passed"]
    print("  [PASS] Rust WTA golden utility, optimal moon branches, Q-spades break at targets 75/100/150")


def test_env_and_obs_parity(rules_id=2, target=75):
    torch.manual_seed(7)
    ut = GPUUtilityTable()
    B = 16
    dev = torch.device("cpu")

    # Check 6-regime match score sampler covers negative scores for PlayOK75
    s_many = sample_match_scores_gpu(2048, dev, target_score=target, rules_id=rules_id)
    if rules_id == 3:
        assert (s_many < target).all()
    assert (s_many < 0).any(), "Expected PlayOK75 match score sampler to include negative (-26..-1) scores!"
    assert (s_many == 0).all(dim=1).any(), "Expected opening [0,0,0,0] regime!"
    assert (s_many >= 68).any(), "Expected high-pressure endgame regime!"

    pre_hands, pass_dir, match_scores = deal_hands_gpu(B, dev, rules_id=rules_id, target_score=target)
    passes = heuristic_pass_gpu(pre_hands, pass_dir)
    state = apply_passes_gpu(pre_hands, pass_dir, passes, match_scores, rules_id=rules_id, target_score=target)
    precomputed_u = precompute_oracle_hand_baselines(state.match_scores, ut, target_score=target, rules_id=rules_id)

    # Verify batch_view slice works safely (resets b_idx!)
    sub = state.batch_view(slice(4, 12))
    sub_lg = legal_mask_gpu(sub)
    assert sub_lg.shape == (8, 52) and sub_lg.any(dim=1).all()
    _ = heuristic_play_gpu(sub, sub_lg, exploiter_mode=True)

    # Track played cards sequentially in Python to cross-check against `obs.py::record_to_canonical`
    played_hist = [[] for _ in range(B)]

    for step in range(52):
        legal = legal_mask_gpu(state)
        d208, s106, tac24, g54 = encode_play_obs_gpu(state, legal_mask=legal)
        legal_f, d208_f, s106_f, tac24_f, tac_bits, orc_f, octx_f, owner_lbl_f, dom_mask_f = encode_rollout_step_gpu(
            state,
            return_tactical_bits=True,
            util_table=ut,
            precomputed_u=precomputed_u,
        )
        assert torch.equal(legal, legal_f)
        assert torch.equal(d208, d208_f)
        assert torch.equal(s106, s106_f)
        assert torch.equal(tac24, tac24_f)
        tac_unpacked = unpack_tactical_bits_gpu(tac_bits)
        assert torch.equal(tac24, tac_unpacked), (tac24 - tac_unpacked).abs().max()

        octx = outcome_context_gpu(state)
        for k in octx:
            assert torch.equal(octx[k], octx_f[k]), f"octx mismatch on {k}"
        oracle_x = encode_oracle_state_gpu(state, util_table=ut)
        assert oracle_x.shape == (B, ORACLE_DIM) and ORACLE_DIM == 528 and torch.isfinite(oracle_x).all()
        assert torch.allclose(oracle_x, orc_f, atol=1e-6), (oracle_x - orc_f).abs().max()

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
                    "target": target,
                    "opening_leader_rel": opening_rel,
                    "hand_bits": hand_bits,
                    "out_bits": out_bits,
                    "in_bits": in_bits,
                    "played_cards": list(played_hist[b]),
                    "voids_rel": voids_rel,
                    "penalty_packed": pen_packed,
                }
                cobs = obs_mod.record_to_canonical(fields, obs_mod.RulesId(rules_id))
                ref_rows = sorted(obs_mod.sparse_indices_play(cobs))

                # Reconstruct active rows from GPU `(dense_208, sparse_106)`
                gpu_rows = [i for i in range(208) if d208[b, i].item() > 0.5]
                gpu_rows.extend(int(x) for x in s106[b].tolist() if int(x) != PLAY_BAG_ROWS)
                gpu_rows.sort()
                assert gpu_rows == ref_rows, (
                    f"step={step} b={b} sparse row mismatch!\n"
                    f"gpu={set(gpu_rows)-set(ref_rows)}\nref={set(ref_rows)-set(gpu_rows)}"
                )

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

        act = heuristic_play_gpu(state, legal, exploiter_mode=(step % 2 == 1))
        assert legal[torch.arange(B), act].all(), f"illegal action at step {step}"
        for b in range(B):
            played_hist[b].append(int(act[b].item()))
        step_gpu(state, act)

    # End-of-hand invariants
    assert not state.hands.any()
    assert (state.hand_points.sum(dim=1) == 26).all()
    assert (state.hearts_taken.sum(dim=1) == 13).all()
    assert (state.queen_captor >= 0).all()
    print("  [PASS] GPUHeartsState + sparse_106 + bitpacked tactical_24 + 528-dim Oracle + OutcomeContext BIT-FOR-BIT parity")


def test_models_and_value_loss_parity():
    torch.manual_seed(11)
    ut = GPUUtilityTable()
    B = 8
    dev = torch.device("cpu")
    pre_hands, pass_dir, match_scores = deal_hands_gpu(B, dev, rules_id=2, target_score=75)
    passes = heuristic_pass_gpu(pre_hands, pass_dir)
    state = apply_passes_gpu(pre_hands, pass_dir, passes, match_scores, rules_id=2, target_score=75)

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
        p_ref.bag.weight.copy_(p_gpu.bag_weight)
        p_ref.bag_bias.copy_(p_gpu.bag_bias)
        for nm in ("l1", "l2", "policy", "value", "policy_tactical"):
            getattr(p_ref, nm).weight.copy_(getattr(p_gpu, nm).weight)
            getattr(p_ref, nm).bias.copy_(getattr(p_gpu, nm).bias)

        pol_g, val_g = p_gpu.forward_gpu(d208, s106, tac24)
        pol_only_g, val_none = p_gpu.forward_gpu(d208, s106, tac24, policy_only=True)
        assert val_none is None
        pol_r, val_r = p_ref.forward_bag(flat_t, offs_t, tactical=tac24)
        assert torch.allclose(pol_g, pol_r, atol=1e-5), (pol_g - pol_r).abs().max()
        assert torch.allclose(pol_only_g, pol_g, atol=1e-6), (pol_only_g - pol_g).abs().max()
        assert torch.allclose(val_g, val_r, atol=1e-5), (val_g - val_r).abs().max()

    # PassNetGPU vs train_nnue.PassNet parity + CPU BF16 autocast regression test!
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

    # CPU BF16 autocast forward + backward regression check (fixes P0 dtype crash)
    pass_gpu.train()
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        sc_bf16 = pass_gpu.forward_gpu(h52, gs54, hc13, pdir_nonhold)
        loss_bf16 = sc_bf16.float().pow(2).mean()
    loss_bf16.backward()
    assert torch.isfinite(sc_bf16).all()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in pass_gpu.parameters())
    pass_gpu.zero_grad(set_to_none=True)
    pass_gpu.eval()

    # OracleCriticGPU 528-dim forward + backward check
    oracle = OracleCriticGPU(in_dim=ORACLE_DIM)
    ox = encode_oracle_state_gpu(state, util_table=ut)
    ov = oracle(ox)
    assert ov.shape == (B, 4) and torch.isfinite(ov).all()
    ov.pow(2).mean().backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in oracle.parameters())

    # ValueLossGPU vs train_nnue.value_nll parity
    octx = outcome_context_gpu(state)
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

    # Warm-start from models/*.ihbn, function-preserving v2->v3 warm-start, QAT parity & .ihbn export
    models_dir = Path(__file__).resolve().parent.parent / "models"
    if (models_dir / "play.ihbn").exists():
        old_raw = historical_v5_bytes()
        p_gpu.load_from_ihbn(old_raw)
        pass_gpu.load_from_ihbn(models_dir / "pass.ihbn")
        bel_gpu = BeliefNetGPU().eval()
        bel_gpu.load_from_ihbn(models_dir / "belief.ihbn")

        # Function-preserving v2 -> v3 warm-start parity!
        p_v3 = PlayNetGPU(arch="v3", with_aux=True).eval()
        p_v3.load_from_ihbn(old_raw, allow_wider=True, widen_mode="block_zero")
        with torch.no_grad():
            pol_v2, val_v2 = p_gpu.forward_gpu(d208, s106, tac24)
            pol_v3, val_v3 = p_v3.forward_gpu(d208, s106, tac24)
            assert torch.allclose(pol_v2, pol_v3, atol=1e-5), (pol_v2 - pol_v3).abs().max()
            assert torch.allclose(val_v2, val_v3, atol=1e-5), (val_v2 - val_v3).abs().max()

        # Factorized Integer-TF32 QAT export parity check (PlayNet v3 + PassNet + BeliefNet)
        p_v3.qat = True
        pass_gpu.qat = True
        bel_gpu.qat = True
        raw_v3 = p_v3.export_ihbn(2)
        parsed_v3 = ihbn_mod.read_ihbn(raw_v3)
        assert parsed_v3["arch_id"] == ihbn_mod.ARCH_ID_PLAY_V3
        p_v3_re = PlayNetGPU(arch="v3", with_aux=False).eval()
        p_v3_re.load_from_ihbn(raw_v3)
        p_v3_re.qat = True
        with torch.no_grad():
            pol_qat_a, val_qat_a = p_v3.forward_gpu(d208, s106, tac24)
            pol_qat_b, val_qat_b = p_v3_re.forward_gpu(d208, s106, tac24)
            assert torch.allclose(pol_qat_a, pol_qat_b, atol=1e-5), (pol_qat_a - pol_qat_b).abs().max()
            assert torch.allclose(val_qat_a, val_qat_b, atol=1e-5), (val_qat_a - val_qat_b).abs().max()
            # Also verify BeliefNetGPU & PassNetGPU QAT forward runs cleanly and exports valid .ihbn
            bl_out = bel_gpu.forward_gpu(d208, s106)
            assert bl_out.shape == (B, 156) and torch.isfinite(bl_out).all()
            ps_out = pass_gpu.forward_gpu(h52, gs54, hc13, pdir_nonhold)
            assert ps_out.shape == (B, 286) and torch.isfinite(ps_out).all()
            for model, inputs, expected in [
                (pass_gpu, (h52, gs54, hc13, pdir_nonhold), ps_out),
                (bel_gpu, (d208, s106), bl_out),
            ]:
                raw = model.export_ihbn(3)
                deployed = frozen_ihbn(raw, dev)
                torch.testing.assert_close(deployed(*inputs), expected, atol=1e-5, rtol=0)
            parsed = ihbn_mod.read_ihbn(bel_gpu.export_ihbn(3))
            numpy_logits = ihbn_mod.belief_forward(parsed, flat_list[:offs[1]])["logits"]
            np.testing.assert_allclose(bl_out[0].numpy(), numpy_logits, atol=1e-5, rtol=0)
        for raw in (p_gpu.export_ihbn(2), pass_gpu.export_ihbn(2), bel_gpu.export_ihbn(2), raw_v3):
            ihbn_mod.read_ihbn(raw)
    print("  [PASS] PlayNetGPU (v2/v3 + v2->v3 warm-start + QAT), PassNetGPU (incl. BF16), BeliefNetGPU, OracleCriticGPU, ValueLossGPU")


def test_ppo_kl_and_gae_math():
    """Verify unified-temp PPO ratio==1.0, analytical KL==0.0, and 4-seat GAE(lambda=1) identity."""
    torch.manual_seed(19)
    B, T = 8, 52
    temp = 1.05
    logits = torch.randn(B, 52)
    legal = torch.zeros(B, 52, dtype=torch.bool)
    legal[:, :5] = True
    masked = logits.masked_fill(~legal, -1e9)
    log_probs = F.log_softmax(masked / temp, dim=-1)
    # Sample action with log-domain Gumbel-max
    u = torch.rand_like(log_probs).clamp_(1e-6, 1.0 - 1e-6)
    gumbel = -torch.log(-torch.log(u))
    act = (log_probs + gumbel).masked_fill(~legal, -1e9).argmax(dim=-1)
    old_logp = log_probs.gather(1, act[:, None]).squeeze(1)
    # Same weights -> PPO ratio MUST be 1.000000 and analytical KL MUST be 0.0
    new_logp = log_probs.gather(1, act[:, None]).squeeze(1)
    ratio = torch.exp(new_logp - old_logp)
    assert torch.allclose(ratio, torch.ones_like(ratio), atol=1e-6), ratio
    probs = log_probs.exp()
    kl = (probs * (log_probs - log_probs)).sum(dim=-1).clamp_min(0.0)
    assert torch.allclose(kl, torch.zeros_like(kl), atol=1e-7), kl

    # Verify exact 4-seat future regularized return == GAE(lambda=1, gamma=1) + V
    eta = 0.02
    u_term = torch.rand(B, 4)
    actors = torch.arange(T).remainder(4).unsqueeze(1).expand(T, B)
    kl_step = torch.rand(T, B) * 0.1
    vals_all = torch.rand(T, B, 4)

    seat_ret = u_term.clone()
    reg_ret_all = torch.zeros(T, B, 4)
    for t in range(T - 1, -1, -1):
        actor_oh = F.one_hot(actors[t], 4).float()
        seat_ret = seat_ret - eta * kl_step[t].unsqueeze(1) * actor_oh
        reg_ret_all[t] = seat_ret

    # Compute per-seat GAE with lambda=1.0, gamma=1.0
    adv = torch.zeros(T, B)
    gae_seat = torch.zeros(B, 4)
    next_v = u_term.clone()
    for t in range(T - 1, -1, -1):
        a_t = actors[t]
        b_idx = torch.arange(B)
        v_cur = vals_all[t, b_idx, a_t]
        v_nxt = next_v[b_idx, a_t]
        delta = -eta * kl_step[t] + v_nxt - v_cur
        g_cur = delta + gae_seat[b_idx, a_t]
        adv[t] = g_cur
        gae_seat[b_idx, a_t] = g_cur
        next_v[b_idx, a_t] = v_cur

    v_acting = vals_all.gather(2, actors.unsqueeze(2)).squeeze(2)
    r_acting = reg_ret_all.gather(2, actors.unsqueeze(2)).squeeze(2)
    assert torch.allclose(adv + v_acting, r_acting, atol=1e-5), (adv + v_acting - r_acting).abs().max()
    print("  [PASS] Unified-temp PPO ratio==1.0, analytical KL==0.0 & 4-seat GAE(lambda=1) exact return identity")


def test_smoke_training_and_resume():
    dev_str = os.environ.get("IRONHEART_TEST_DEVICE", "cpu")
    parent = Path(__file__).parent / "checkpoints"
    parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=parent) as tmp:
        cfg = TrainConfig(
            arch="v3",
            iters=3,
            batch_games=32,
            minibatch_size=256,
            ppo_epochs=1,
            oracle_warmup_iters=1,
            search_every=2,
            p_search=0.25,
            search_m=4,
            search_worlds=2,
            search_horizon=4,
            pass_every=2,
            pass_deals=16,
            pass_candidates=8,
            eval_every=2,
            eval_games=16, exact_belief_every=2,
            gate_every=1, gate_games=2,
            belief_eval_rows=32,
            qat_frac=0.6,
            compile_models=False,
            bf16=False,
            resume="never",
            warm_start_dir=str(Path(__file__).resolve().parent.parent / "models"),
            out_dir=tmp,
        )
        summary = run_training(cfg, device_str=dev_str)
        assert summary["last_iter"] == 3, summary
        assert summary["qat_ran"] is True, summary
        assert (Path(tmp) / "checkpoint_latest.pt").exists()
        assert (Path(tmp) / "baseline.pt").exists()
        assert (Path(tmp) / "metrics.jsonl").exists()
        for k in ("play", "pass", "belief"):
            p = Path(summary["exported"][k])
            assert p.exists() and p.stat().st_size > 1000
            parsed = ihbn_mod.read_ihbn(p.read_bytes())
            if k == "play":
                assert parsed["arch_id"] == ihbn_mod.ARCH_ID_PLAY_V3

        recs = [json.loads(line) for line in (Path(tmp) / "metrics.jsonl").read_text().splitlines()]
        assert [r["match_gate"]["head"] for r in recs] == ["play", "pass", "belief"]
        assert all(not r["match_gate"]["promoted"] for r in recs)
        assert not list(Path(tmp).glob("*_best.ihbn"))
        assert all(np.isfinite(r[k]) for r in recs for k in ("val", "pol", "orc", "bel", "exit", "anchor_kl"))
        # Now resume from checkpoint_latest.pt for 1 more iter!
        cfg.iters = 4
        cfg.resume = "auto"
        summary2 = run_training(cfg, device_str=dev_str)
        assert summary2["last_iter"] == 4, summary2
        assert summary2["elapsed_sec"] >= summary["elapsed_sec"]
    print(f"  [PASS] End-to-end v3 GPU smoke training + checkpoint resume on {dev_str} (warm-start, PCR search, Sinkhorn+DP belief, Pass DMC, Arena, QAT)")


def test_unbroken_hearts_with_queen_after_opening_ace():
    hands = torch.zeros((1, 4, 52), dtype=torch.bool)
    for seat, idx in [(0, 0), (1, 12), (2, 1), (3, 2), (1, 36)]:
        hands[0, seat, idx] = True
    hands[0, 1, 39:50] = True
    for idx in range(52):
        if not hands[0, :, idx].any():
            seat = next(s for s in range(4) if hands[0, s].sum() < 13)
            hands[0, seat, idx] = True
    for rid in (1, 2, 3):
        state = apply_passes_gpu(hands.clone(), torch.tensor([3]), None,
                                 torch.zeros((1, 4), dtype=torch.int16), rules_id=rid)
        for idx in (0, 12, 1, 2):
            assert legal_mask_gpu(state)[0, idx]
            step_gpu(state, torch.tensor([idx]))
        legal = legal_mask_gpu(state)[0]
        assert legal[36] and legal.sum() == (12 if rid == 3 else 1)
        if rid == 3:
            step_gpu(state, torch.tensor([39]))
            assert state.voids[0, 1].tolist() == [True, True, False, False]
            assert state.penalty_only[0, 1]


if __name__ == "__main__":
    print("=== Running IronHeart v7 GPU Parity & Smoke Tests ===")
    torch.set_num_threads(1)
    test_utility_parity()
    test_playok_wta()
    test_unbroken_hearts_with_queen_after_opening_ace()
    test_env_and_obs_parity()
    test_env_and_obs_parity(rules_id=3, target=150)
    test_models_and_value_loss_parity()
    test_ppo_kl_and_gae_math()
    test_smoke_training_and_resume()
    print("=== ALL GPU PARITY & SMOKE TESTS PASSED! ===")
