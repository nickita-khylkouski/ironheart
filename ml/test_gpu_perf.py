#!/usr/bin/env python3
"""Fast CPU verification tests for H100 rollout/training optimizations & C<->D suit-isomorphism."""
from __future__ import annotations

import copy
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import gpu_train as train
from gpu_env import (
    _EnvTables,
    _encode_rollout_step_core,
    _heuristic_play_core,
    apply_passes_gpu,
    deal_hands_gpu,
    encode_rollout_step_gpu,
    heuristic_play_gpu,
    legal_mask_gpu,
    oracle_pass_features,
    precompute_oracle_hand_baselines,
    step_gpu,
    swap_cd_obs_gpu,
    swap_cd_state_gpu,
    unpack_tactical_bits_gpu,
)
from gpu_models import BeliefNetGPU, OracleCriticGPU, PassNetGPU, PlayNetGPU, ValueLossGPU
from gpu_utility import GPUUtilityTable


def _counting_compile(fn, counts: dict[str, int], key: str, *, dynamic: bool = False):
    def backend(gm, _inputs):
        counts[key] = counts.get(key, 0) + 1
        return gm.forward

    return torch.compile(fn, backend=backend, fullgraph=True, dynamic=dynamic)


def test_cd_isomorphism_bit_exact():
    """Verify bit-exact C<->D state<->obs equivalence across rules 1/2/3, trick-0 guard, and model outputs."""
    dev = torch.device("cpu")
    tb = _EnvTables.get(dev)
    util_table = GPUUtilityTable().to(dev)
    play_net = PlayNetGPU(arch="v3", with_aux=True).to(dev).eval()
    belief_net = BeliefNetGPU().to(dev).eval()
    oracle_net = OracleCriticGPU().to(dev).eval()

    for rules_id, target_score in ((1, 100), (2, 75), (3, 75), (3, 150)):
        torch.manual_seed(100 + rules_id * 17 + target_score)
        B = 12
        pre_hands, pass_dir, match_scores = deal_hands_gpu(
            B, dev, rules_id=rules_id, target_score=target_score
        )
        state = apply_passes_gpu(
            pre_hands, pass_dir, None, match_scores, rules_id=rules_id, target_score=target_score
        )
        # Trick 0 MUST reject swap_cd_state_gpu unless allow_trick0=True
        for step in range(4):
            try:
                swap_cd_state_gpu(state)
                raise AssertionError(f"Expected ValueError at trick 0 step={step}")
            except ValueError:
                pass
            legal, d, sp, tac, tb_bits, ox, octx, own, dom = encode_rollout_step_gpu(
                state, return_tactical_bits=True, util_table=util_table
            )
            act = legal.long().argmax(dim=1)
            # enforce_post_trick0=True MUST leave trick-0 rows untouched even with all-True mask!
            all_true = torch.ones(B, dtype=torch.bool, device=dev)
            d2, sp2, tb2, ox2, act2, _, _, own2, dom2 = swap_cd_obs_gpu(
                d, sp, tb_bits, oracle_x=ox, action=act, owner=own, dom_mask=dom,
                mask=all_true, enforce_post_trick0=True, tb=tb,
            )
            assert torch.equal(d, d2)
            assert torch.equal(sp, sp2)
            assert torch.equal(tb_bits, tb2)
            assert torch.equal(ox, ox2)
            assert torch.equal(act, act2)
            assert torch.equal(own, own2)
            assert torch.equal(dom, dom2)
            step_gpu(state, act)

        # Now at trick_idx == 1 (step == 4): fork swapped twin and step BOTH to ply 51!
        sw_state = swap_cd_state_gpu(state)
        checked_plies = 0
        for step in range(4, 52):
            legal, d, sp, tac, tb_bits, ox, octx, own, dom = encode_rollout_step_gpu(
                state, return_tactical_bits=True, util_table=util_table
            )
            legal_s, d_s, sp_s, tac_s, tb_bits_s, ox_s, octx_s, own_s, dom_s = encode_rollout_step_gpu(
                sw_state, return_tactical_bits=True, util_table=util_table
            )
            # Random legal action
            logits = torch.randn(B, 52)
            act = logits.masked_fill(~legal, -1e9).argmax(dim=1)
            anc = torch.randn(B, 52)
            pi_s = torch.softmax(logits.masked_fill(~legal, -1e9), dim=1)

            d_m, sp_m, tb_m, ox_m, act_m, anc_m, pi_m, own_m, dom_m = swap_cd_obs_gpu(
                d, sp, tb_bits, oracle_x=ox, action=act, anchor_logp=anc, pi_search=pi_s,
                owner=own, dom_mask=dom, mask=None, enforce_post_trick0=True, tb=tb,
            )
            # 1. Bit-exact equality between swap_cd_obs_gpu(obs(state)) and obs(swap_cd_state_gpu(state))
            assert torch.equal(d_m, d_s), f"dense mismatch at rules={rules_id} step={step}"
            assert torch.equal(sp_m, sp_s), f"sparse mismatch at rules={rules_id} step={step}"
            assert torch.equal(tb_m, tb_bits_s), f"tac_bits mismatch at rules={rules_id} step={step}"
            tac_m = unpack_tactical_bits_gpu(tb_m, tb=tb)
            assert torch.equal(tac_m, tac_s), f"tactical_24 mismatch at rules={rules_id} step={step}"
            assert torch.equal(ox_m, ox_s), f"oracle_x mismatch at rules={rules_id} step={step}"
            assert torch.equal(own_m, own_s), f"owner mismatch at rules={rules_id} step={step}"
            assert torch.equal(dom_m, dom_s), f"dom_mask mismatch at rules={rules_id} step={step}"
            assert torch.equal(d_m[:, 156:208] > 0.5, legal_s), f"legal mismatch at rules={rules_id} step={step}"
            assert torch.equal(act_m, tb.cd_card_perm[act])
            assert torch.equal(anc_m, anc[:, tb.cd_card_perm])
            assert torch.equal(pi_m, pi_s[:, tb.cd_card_perm])
            for k in ("h", "table_hearts", "candidate_w", "queen_completed", "queen_bundled"):
                assert torch.equal(octx[k], octx_s[k]), f"octx[{k}] mismatch at rules={rules_id} step={step}"

            # 2. Involution: swapping twice recovers exact original tensors
            d_inv, sp_inv, tb_inv, ox_inv, act_inv, anc_inv, pi_inv, own_inv, dom_inv = swap_cd_obs_gpu(
                d_m, sp_m, tb_m, oracle_x=ox_m, action=act_m, anchor_logp=anc_m, pi_search=pi_m,
                owner=own_m, dom_mask=dom_m, mask=None, enforce_post_trick0=True, tb=tb,
            )
            assert torch.equal(d_inv, d)
            assert torch.equal(sp_inv, sp)
            assert torch.equal(tb_inv, tb_bits)
            assert torch.equal(ox_inv, ox)
            assert torch.equal(act_inv, act)
            assert torch.equal(anc_inv, anc)
            assert torch.equal(pi_inv, pi_s)
            assert torch.equal(own_inv, own)
            assert torch.equal(dom_inv, dom)

            # 3. Neural network forward outputs match on swapped obs vs swapped state
            if step in (4, 17, 35, 47):
                with torch.no_grad():
                    p1, v1 = play_net(d_m, sp_m, tac_m)
                    p2, v2 = play_net(d_s, sp_s, tac_s)
                    torch.testing.assert_close(p1, p2, rtol=0.0, atol=0.0)
                    torch.testing.assert_close(v1, v2, rtol=0.0, atol=0.0)
                    torch.testing.assert_close(belief_net(d_m, sp_m), belief_net(d_s, sp_s), rtol=0.0, atol=0.0)
                    torch.testing.assert_close(oracle_net(ox_m), oracle_net(ox_s), rtol=0.0, atol=0.0)

            step_gpu(state, act)
            step_gpu(sw_state, act_m)
            checked_plies += 1

        assert checked_plies == 48
        # Final hand outcomes are 100% identical between twin hands!
        assert torch.equal(state.hand_points, sw_state.hand_points)
        assert torch.equal(state.hearts_taken, sw_state.hearts_taken)
        assert torch.equal(state.queen_captor, sw_state.queen_captor)

    print("PASS test_cd_isomorphism_bit_exact")


def test_compiled_cores_graph_counts_and_parity():
    """Verify compiled rollout & training cores capture tiny static graph counts and match eager bit-for-bit."""
    dev = torch.device("cpu")
    tb = _EnvTables.get(dev)
    util_table = GPUUtilityTable().to(dev)
    counts: dict[str, int] = {}

    enc_c = _counting_compile(_encode_rollout_step_core, counts, "encode")
    heur_c = _counting_compile(_heuristic_play_core, counts, "heur")
    u01_c = _counting_compile(train._u01_live_core, counts, "u01_live")
    prep_c = _counting_compile(train._prepare_mb_core, counts, "prep_mb")
    loss_c = _counting_compile(train._play_loss_core, counts, "play_loss")
    sink_c = _counting_compile(train._sinkhorn_belief_loss_core, counts, "sinkhorn")
    gae_c = _counting_compile(train._finalize_rollout_gae_core, counts, "gae")

    B = 16
    for target_score in (75, 100, 150):
        torch.manual_seed(777 + target_score)
        pre_hands, pass_dir, match_scores = deal_hands_gpu(B, dev, rules_id=3, target_score=target_score)
        state = apply_passes_gpu(pre_hands, pass_dir, None, match_scores, rules_id=3, target_score=target_score)
        pf = oracle_pass_features(state)
        pre_u = precompute_oracle_hand_baselines(state.match_scores, util_table, target_score=target_score, rules_id=3)
        u_live_buf = pre_u[0].clone()

        target_u01 = tb.get_target_tensors(target_score)[2]
        for step in range(52):
            if step > 0 and (step & 3) == 0:
                u_live_buf.copy_(u01_c(util_table, state.match_scores, state.hand_points, target_u01, 3))
            forced = step == 0 or step >= 48
            ref = encode_rollout_step_gpu(
                state, return_tactical_bits=True, unpack_tactical=not forced,
                util_table=util_table, precomputed_u=pre_u, pass_features=pf,
            )
            got = encode_rollout_step_gpu(
                state, return_tactical_bits=True, unpack_tactical=not forced,
                util_table=util_table, precomputed_u=pre_u, pass_features=pf,
                u_live_abs=u_live_buf, core=enc_c,
            )
            for idx_t in (0, 1, 2, 4, 5, 7, 8):
                assert torch.equal(ref[idx_t], got[idx_t]), f"encode mismatch idx={idx_t} step={step}"
            if not forced:
                assert torch.equal(ref[3], got[3])
            for k in ref[6]:
                assert torch.equal(ref[6][k], got[6][k])

            legal = ref[0]
            if not forced:
                h_ref = heuristic_play_gpu(state, legal, exploiter_mode=True, human_meta=False)
                h_got = heuristic_play_gpu(state, legal, exploiter_mode=True, human_meta=False, core=heur_c)
                assert torch.equal(h_ref, h_got)
                hm_ref = heuristic_play_gpu(state, legal, exploiter_mode=True, human_meta=True)
                hm_got = heuristic_play_gpu(state, legal, exploiter_mode=True, human_meta=True, core=heur_c)
                assert torch.equal(hm_ref, hm_got)
                act = h_got
            else:
                act = legal.long().argmax(dim=1)
            step_gpu(state, act)

    assert counts["encode"] <= 4, f"Too many encode graphs: {counts}"
    assert counts["heur"] <= 4, f"Too many heur graphs: {counts}"
    assert counts["u01_live"] == 1, f"Expected 1 u01_live graph across mixed targets, got: {counts}"

    # Verify training cores compile cleanly with fullgraph=True and exact parity
    torch.manual_seed(123)
    play_net = PlayNetGPU(arch="v3", with_aux=True).to(dev)
    oracle_net = OracleCriticGPU().to(dev)
    pass_net = PassNetGPU().to(dev)
    belief_net = BeliefNetGPU().to(dev)
    val_loss_fn = ValueLossGPU().to(dev)
    cfg = train.TrainConfig(batch_games=8, minibatch_size=104, ppo_epochs=1, rules_id=3, target_score=75)
    rollout = train.collect_selfplay_rollout(
        play_net, play_net, play_net, oracle_net, pass_net, util_table, cfg, dev,
        finalize_gae_core=gae_c,
    )
    assert counts["gae"] == 1, counts

    idx = torch.arange(104)
    torch.manual_seed(99)
    mb_ref = train._prepare_mb_core(
        rollout["dense"][idx], rollout["sparse"][idx], rollout["tac_bits"][idx], rollout["oracle_x"][idx],
        rollout["action"][idx], rollout["anchor_logp"][idx], rollout["owner"][idx], rollout["dom_mask"][idx],
        torch.long, torch.float32, torch.float32, True, tb,
    )
    torch.manual_seed(99)
    mb_got = prep_c(
        rollout["dense"][idx], rollout["sparse"][idx], rollout["tac_bits"][idx], rollout["oracle_x"][idx],
        rollout["action"][idx], rollout["anchor_logp"][idx], rollout["owner"][idx], rollout["dom_mask"][idx],
        torch.long, torch.float32, torch.float32, True, tb,
    )
    for a, b in zip(mb_ref, mb_got):
        if a is None:
            assert b is None
        else:
            assert torch.equal(a, b)
    assert counts["prep_mb"] == 1, counts

    dense, sparse, tactical, legal, _ox, action, anc_mb, owner, dom_mask, applied_swap = mb_got
    pol_l, val_l, aux = play_net(dense, sparse, tactical, return_aux=True)
    args = (
        pol_l, val_l, aux["ownership"], aux["points"], aux["qs"], aux["moon"],
        legal, action, rollout["is_learner"][idx].float(), rollout["logp_old"][idx], rollout["adv"][idx],
        rollout["ctx_h"][idx], rollout["ctx_th"][idx], rollout["ctx_cw"][idx], rollout["ctx_qc"][idx], rollout["ctx_qb"][idx],
        rollout["hearts_rel"][idx].float(), rollout["pts_rel"][idx].float(), rollout["queen_rel"][idx], owner, dom_mask,
        anc_mb, val_loss_fn, 1.05, 0.2, 0.03, 0.08, 0.015, 0.08, 0.35, 0.04, True,
    )
    out_ref = train._play_loss_core(*args)
    out_got = loss_c(*args)
    for a, b in zip(out_ref, out_got):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)
    assert counts["play_loss"] == 1, counts

    # Verify decoupled _exit_kl_core matches swapped pi_search distillation exactly
    pi_s_raw = torch.softmax(torch.randn(104, 52).masked_fill(~(rollout["dense"][idx, 156:208] != 0), -1e9), dim=1)
    has_s = torch.rand(104) < 0.25
    pi_s_swapped = torch.where(applied_swap[:, None], pi_s_raw[:, tb.cd_card_perm], pi_s_raw)
    has_s_f = has_s.float() * rollout["is_learner"][idx].float()
    kl_expected = (train.policy_distill_kl(pi_s_swapped, pol_l, legal) * has_s_f).sum() / has_s_f.sum().clamp_min(1.0)
    kl_got = train._exit_kl_core(pi_s_raw, pol_l, legal, has_s, rollout["is_learner"][idx].float(), applied_swap, tb)
    torch.testing.assert_close(kl_got, kl_expected, rtol=1e-6, atol=1e-6)

    bel_logits1 = belief_net(dense, sparse).detach().requires_grad_(True)
    bel_logits2 = bel_logits1.detach().clone().requires_grad_(True)
    b_ref = train._sinkhorn_belief_loss_core(bel_logits1, owner, dom_mask)
    b_ref.backward()
    sink_runner = train._SinkhornBeliefLossRunner(
        compile_fn=lambda fn, name: _counting_compile(fn, counts, name)
    )
    b_got = sink_runner(bel_logits2, owner, dom_mask)
    b_got.backward()
    torch.testing.assert_close(b_ref, b_got, rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(bel_logits1.grad, bel_logits2.grad, rtol=1e-4, atol=1e-5)
    for k in ("sinkhorn_init", "sinkhorn_step2", "sinkhorn_newton", "sinkhorn_tail"):
        assert counts[k] <= 2, counts

    print("PASS test_compiled_cores_graph_counts_and_parity:", counts)


def test_oom_safe_microbatch_recovery():
    """Verify OOM during a large logical minibatch halves micro_mb cleanly and recovers without double-stepping."""
    dev = torch.device("cpu")
    util_table = GPUUtilityTable().to(dev)
    torch.manual_seed(42)

    play_ref = PlayNetGPU(arch="v2", with_aux=True).to(dev)
    oracle_ref = OracleCriticGPU().to(dev)
    belief_ref = BeliefNetGPU().to(dev)
    pass_net = PassNetGPU().to(dev)
    val_loss_fn = ValueLossGPU().to(dev)

    # 40 games * 52 plies = 2080 transitions -> logical mb=2048 halves to micro_mb=1024 on OOM
    cfg = train.TrainConfig(
        arch="v2", batch_games=40, minibatch_size=2048, ppo_epochs=1,
        rules_id=3, target_score=75, cd_symmetry_aug=False,
    )
    rollout = train.collect_selfplay_rollout(
        play_ref, play_ref, play_ref, oracle_ref, pass_net, util_table, cfg, dev
    )

    play_oom = copy.deepcopy(play_ref)
    oracle_oom = copy.deepcopy(oracle_ref)
    belief_oom = copy.deepcopy(belief_ref)

    opt_p1 = torch.optim.SGD(play_ref.parameters(), lr=1e-3)
    opt_o1 = torch.optim.SGD(oracle_ref.parameters(), lr=1e-3)
    opt_b1 = torch.optim.SGD(belief_ref.parameters(), lr=1e-3)
    torch.manual_seed(999)
    m_ref = train.train_play_and_belief_step(
        play_ref, oracle_ref, belief_ref, val_loss_fn, opt_p1, opt_o1, opt_b1, rollout, cfg, dev
    )

    oom_triggered = {"n": 0}

    def flaky_update(net, dense, sparse, tactical, freeze_trunk):
        if dense.shape[0] > 1024:
            oom_triggered["n"] += 1
            raise torch.cuda.OutOfMemoryError("simulated CUDA OOM at micro_mb=2048")
        return train._play_update(net, dense, sparse, tactical, freeze_trunk)

    opt_p2 = torch.optim.SGD(play_oom.parameters(), lr=1e-3)
    opt_o2 = torch.optim.SGD(oracle_oom.parameters(), lr=1e-3)
    opt_b2 = torch.optim.SGD(belief_oom.parameters(), lr=1e-3)
    torch.manual_seed(999)
    m_oom = train.train_play_and_belief_step(
        play_oom, oracle_oom, belief_oom, val_loss_fn, opt_p2, opt_o2, opt_b2, rollout, cfg, dev,
        update_forward=flaky_update,
    )

    assert oom_triggered["n"] == 1, f"Expected 1 OOM trigger, got {oom_triggered}"
    # Oracle & Belief losses are exact linear averages -> weights match closely!
    for p1, p2 in zip(oracle_ref.parameters(), oracle_oom.parameters()):
        torch.testing.assert_close(p1, p2, rtol=1e-4, atol=1e-5)
    for k in ("pol", "val", "aux", "orc", "bel"):
        assert abs(m_ref[k] - m_oom[k]) < 2e-2, (k, m_ref[k], m_oom[k])
    print("PASS test_oom_safe_microbatch_recovery:", {k: round(m_oom[k], 4) for k in ("pol", "val", "orc", "bel")})


def test_static_cached_play_qat():
    """Verify _static_cached_play_qat matches cached_play_qat bit-for-bit with constant data_ptr across updates."""
    dev = torch.device("cpu")
    torch.manual_seed(77)
    net = PlayNetGPU(arch="v3", with_aux=False).to(dev)
    net.qat = True
    d = torch.randint(0, 2, (8, 208)).float()
    s = torch.zeros((8, 106), dtype=torch.long)
    t = torch.randn(8, 52, 24)

    with train.cached_play_qat(net):
        p_ref1, v_ref1 = net(d, s, t)
    with train._static_cached_play_qat(net):
        ptrs1 = [(layer.weight.ihbn_q.data_ptr(), layer.weight.ihbn_scale.data_ptr())
                 for layer in (net.bag, net.l1, net.l2, net.policy, net.policy_tactical, net.value)]
        p_got1, v_got1 = net(d, s, t)
    assert not hasattr(net.l1.weight, "ihbn_q")
    assert torch.equal(p_ref1, p_got1)
    assert torch.equal(v_ref1, v_got1)

    # Mutate weights (simulating AdamW step) and confirm in-place update keeps identical data_ptr!
    with torch.no_grad():
        net.l1.weight.add_(0.05)
        net.bag.weight[:208].add_(0.02)
    with train.cached_play_qat(net):
        p_ref2, v_ref2 = net(d, s, t)
    with train._static_cached_play_qat(net):
        ptrs2 = [(layer.weight.ihbn_q.data_ptr(), layer.weight.ihbn_scale.data_ptr())
                 for layer in (net.bag, net.l1, net.l2, net.policy, net.policy_tactical, net.value)]
        p_got2, v_got2 = net(d, s, t)
    assert ptrs1 == ptrs2, f"Expected static buffer pointers, got {ptrs1} != {ptrs2}"
    assert torch.equal(p_ref2, p_got2)
    assert torch.equal(v_ref2, v_got2)
    assert not torch.equal(p_got1, p_got2)
    print("PASS test_static_cached_play_qat")


if __name__ == "__main__":
    torch.set_num_threads(1)
    test_cd_isomorphism_bit_exact()
    test_compiled_cores_graph_counts_and_parity()
    test_oom_safe_microbatch_recovery()
    test_static_cached_play_qat()
    print("ALL GPU PERF & C<->D ISOMORPHISM TESTS PASSED!")
