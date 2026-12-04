"""Fast CPU tests (<5s) for IronHeart V4 Transformer Teacher, Distilled Student, & Distillation Loss."""
from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

_ML_DIR = str(Path(__file__).resolve().parent)
if _ML_DIR not in sys.path:
    sys.path.insert(0, _ML_DIR)

import arch_v4_transformer as v4
import ihbn as ihbn_mod
from gpu_env import (
    PLAY_BAG_ROWS,
    apply_passes_gpu,
    deal_hands_gpu,
    encode_play_obs_gpu,
    legal_mask_gpu,
    outcome_context_gpu,
    step_gpu,
)
from gpu_models import PlayNetGPU


def _make_game_batch(batch_size: int = 8, plies: int = 18, seed: int = 42, rules_id: int = 3):
    """Build a deterministic `GPUHeartsState` on CPU advanced `plies` steps into a hand."""
    torch.manual_seed(seed)
    dev = torch.device("cpu")
    hands, pass_dir, scores = deal_hands_gpu(batch_size, dev, rules_id=rules_id, target_score=75)
    state = apply_passes_gpu(hands, pass_dir, None, scores, rules_id=rules_id, target_score=75)
    for _ in range(plies):
        legal = legal_mask_gpu(state)
        action = legal.long().argmax(dim=1)
        step_gpu(state, action)
    return state


def _rotate_state_seats(state, shift: int):
    """Rotate all absolute seats by `shift` (mod 4) to test exact relative-seat invariance."""
    from dataclasses import replace

    B = state.batch_size
    s = shift & 3
    # New seat `a` gets old seat `(a - s) & 3`
    inv_perm = torch.tensor([(a - s) & 3 for a in range(4)], dtype=torch.long)

    def _rot_seat_idx(t: torch.Tensor) -> torch.Tensor:
        return torch.where((t >= 0) & (t < 4), (t + s) & 3, t)

    return replace(
        state,
        hands=state.hands[:, inv_perm, :].clone(),
        out_cards=state.out_cards[:, inv_perm, :].clone(),
        in_cards=state.in_cards[:, inv_perm, :].clone(),
        match_scores=state.match_scores[:, inv_perm].clone(),
        played_actor=torch.where(
            state.played_bool, ((state.played_actor.long() + s) & 3).to(state.played_actor.dtype), state.played_actor
        ),
        voids=state.voids[:, inv_perm, :].clone(),
        penalty_only=state.penalty_only[:, inv_perm].clone(),
        hand_points=state.hand_points[:, inv_perm].clone(),
        hearts_taken=state.hearts_taken[:, inv_perm].clone(),
        queen_captor=_rot_seat_idx(state.queen_captor),
        hand_sizes=state.hand_sizes[:, inv_perm].clone(),
        opening_leader=_rot_seat_idx(state.opening_leader),
        current_leader=_rot_seat_idx(state.current_leader),
        cur_trick_winner=_rot_seat_idx(state.cur_trick_winner),
        card_owner_abs=((state.card_owner_abs.long() + s) & 3).to(state.card_owner_abs.dtype),
    )


def _complete_hand_targets(state):
    """Roll out a copy of `state` to trick 13 to get exact valid ground-truth outcome & owner labels."""
    from dataclasses import replace

    # Deep-copy tensors so we don't mutate `state`
    sim = replace(
        state,
        hands=state.hands.clone(),
        played_ord=state.played_ord.clone(),
        played_actor=state.played_actor.clone(),
        played_bool=state.played_bool.clone(),
        voids=state.voids.clone(),
        penalty_only=state.penalty_only.clone(),
        hand_points=state.hand_points.clone(),
        hearts_taken=state.hearts_taken.clone(),
        queen_captor=state.queen_captor.clone(),
        hand_sizes=state.hand_sizes.clone(),
        current_leader=state.current_leader.clone(),
        hearts_broken=state.hearts_broken.clone(),
        cur_trick_cards=state.cur_trick_cards.clone(),
        cur_lead_suit=state.cur_lead_suit.clone(),
        cur_trick_winner=state.cur_trick_winner.clone(),
        cur_trick_win_rank=state.cur_trick_win_rank.clone(),
        cur_trick_pts=state.cur_trick_pts.clone(),
        cur_trick_has_qs=state.cur_trick_has_qs.clone(),
    )
    my = state.current_actor
    B = state.batch_size
    abs_of_rel = (my[:, None] + torch.arange(4)[None, :]) & 3

    # True relative opponent owner per card: 0,1,2 for rel seats 1,2,3; -1 for self/played
    rel_owner = (state.card_owner_abs.long() - my[:, None]) & 3  # 0=self, 1..3=opps
    unseen = (~state.hands[state.b_idx, my]) & (~state.played_bool)
    target_owner = torch.where(unseen & (rel_owner > 0), rel_owner - 1, -1)

    while sim.step_idx < 52:
        legal = legal_mask_gpu(sim)
        step_gpu(sim, legal.long().argmax(dim=1))

    target_hearts_rel = sim.hearts_taken.gather(1, abs_of_rel)
    target_queen_rel = (sim.queen_captor - my) & 3

    # Valid simplex target U01 from final hand points (lower pts -> higher win prob)
    final_pts_rel = sim.hand_points.gather(1, abs_of_rel).float()
    target_u01 = F.softmax(-0.15 * final_pts_rel, dim=-1)
    return target_hearts_rel, target_queen_rel, target_u01, target_owner


# ---------------------------------------------------------------------------
# 1. Teacher Forward / Backward, Shapes, Empty History (L=0), BF16 Autocast
# ---------------------------------------------------------------------------


def test_teacher_forward_backward_shapes_and_grads():
    torch.manual_seed(0)
    cfg = v4.V4TeacherConfig(d_model=128, n_heads=4, d_ff=256, n_hist_layers=2, n_card_layers=2, utility_hidden=64)
    teacher = v4.PlayBeliefTransformerV4(cfg)

    state = _make_game_batch(batch_size=6, plies=19, seed=101)
    _, _, tac24, _ = encode_play_obs_gpu(state)
    base_u = torch.full((6, 4), 0.25)
    t_inp, _ = v4.extract_v4_teacher_inputs_from_state(state, tactical_24=tac24, base_u=base_u)

    out = teacher(t_inp)
    assert out.policy_logits.shape == (6, 52)
    assert out.masked_policy_logits.shape == (6, 52)
    assert out.value_logits.shape == (6, 149)
    assert out.utility_residual.shape == (6, 4)
    assert out.utility_pred.shape == (6, 4)
    assert out.belief_logits.shape == (6, 52, 3)
    assert out.masked_belief_logits.shape == (6, 52, 3)

    # All outputs finite
    for t in (
        out.policy_logits,
        out.masked_policy_logits,
        out.value_logits,
        out.utility_residual,
        out.utility_pred,
        out.belief_logits,
        out.masked_belief_logits,
    ):
        assert torch.isfinite(t).all()

    # Zero-init utility residual preserves baseline exactly at step 0
    assert torch.allclose(out.utility_residual, torch.zeros_like(out.utility_residual), atol=1e-7)
    assert torch.allclose(out.utility_pred, base_u, atol=1e-6)

    # policy_only fast path parity
    out_pol = teacher(t_inp, policy_only=True)
    assert out_pol.value_logits is None and out_pol.utility_residual is None and out_pol.belief_logits is None
    assert torch.allclose(out_pol.policy_logits, out.policy_logits, atol=1e-6)

    # Backward pass: verify every core head & trunk gets finite non-zero gradients
    target_u = torch.tensor([[0.10, 0.40, 0.30, 0.20]]).expand(6, 4)
    loss = (
        out.policy_logits.square().mean()
        + out.value_logits.square().mean()
        + (out.utility_pred - target_u).square().mean()
        + out.belief_logits.square().mean()
    )
    loss.backward()
    grad_norms = {name: p.grad.norm().item() for name, p in teacher.named_parameters() if p.grad is not None}
    assert len(grad_norms) == len(list(teacher.parameters()))
    assert all(np.isfinite(v) for v in grad_norms.values())
    assert grad_norms["hist_blocks.0.attn.qkv_proj.weight"] > 0.0
    assert grad_norms["card_blocks.0.cross_attn.q_proj.weight"] > 0.0
    assert grad_norms["utility_res_net.3.weight"] > 0.0
    assert grad_norms["belief_card_head.2.weight"] > 0.0


def test_teacher_empty_history_ply0_no_nan():
    """Ply 0 (trick 0 lead 2C, L=0) must produce finite outputs and finite gradients (no SDPA NaN)."""
    torch.manual_seed(1)
    cfg = v4.V4TeacherConfig(d_model=128, n_heads=4, d_ff=256, n_hist_layers=1, n_card_layers=2, utility_hidden=64)
    teacher = v4.PlayBeliefTransformerV4(cfg)

    state = _make_game_batch(batch_size=4, plies=0, seed=7)
    t_inp, tr_sp = v4.extract_v4_teacher_inputs_from_state(state)
    assert not t_inp.hist_valid.any()
    assert (tr_sp == v4.TRICK_REL_BAG_ROWS).all()

    out = teacher(t_inp)
    assert torch.isfinite(out.policy_logits).all()
    assert torch.isfinite(out.value_logits).all()
    assert torch.isfinite(out.utility_pred).all()
    assert torch.isfinite(out.belief_logits).all()

    # Single legal move (2C) gets probability 1.0
    probs = F.softmax(out.masked_policy_logits, dim=-1)
    assert torch.allclose(probs[:, 0], torch.ones(4), atol=1e-6)
    assert torch.allclose(probs[:, 1:], torch.zeros(4, 51), atol=1e-6)

    (out.policy_logits.sum() + out.value_logits.sum() + out.utility_pred.sum() + out.belief_logits.sum()).backward()
    for p in teacher.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()


def test_teacher_bf16_autocast_forward():
    """Verify H100 BF16 autocast path executes cleanly with finite outputs."""
    torch.manual_seed(2)
    cfg = v4.V4TeacherConfig(d_model=128, n_heads=4, d_ff=256, n_hist_layers=1, n_card_layers=1, utility_hidden=64)
    teacher = v4.PlayBeliefTransformerV4(cfg)
    state = _make_game_batch(batch_size=4, plies=14, seed=19)
    t_inp, _ = v4.extract_v4_teacher_inputs_from_state(state)

    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out = teacher(t_inp)
    assert torch.isfinite(out.policy_logits).all()
    assert torch.isfinite(out.value_logits).all()
    assert torch.isfinite(out.utility_pred).all()
    assert torch.isfinite(out.belief_logits).all()


# ---------------------------------------------------------------------------
# 2. Student Forward / Backward, QAT, Warm-Start from v3, IHBN Descriptors
# ---------------------------------------------------------------------------


def test_student_forward_backward_qat_and_warm_start():
    torch.manual_seed(3)
    student = v4.PlayNetV4Student(v4.V4StudentConfig())
    state = _make_game_batch(batch_size=8, plies=22, seed=55)
    dense_208, sparse_106, tac_24, _ = encode_play_obs_gpu(state)
    base_u = torch.tensor([[0.65, 0.15, 0.12, 0.08]]).expand(8, 4).clone()
    t_inp, trick_rel = v4.extract_v4_teacher_inputs_from_state(state, tactical_24=tac_24, base_u=base_u)

    # FP32 forward
    out = student(
        dense_208,
        sparse_106,
        tac_24,
        trick_rel_sparse=trick_rel,
        score_ctx=t_inp.score_ctx,
        base_u=base_u,
        legal_mask=t_inp.legal_mask,
        domain_mask=t_inp.domain_mask,
    )
    assert out.policy_logits.shape == (8, 52)
    assert out.value_logits.shape == (8, 149)
    assert out.utility_residual.shape == (8, 4)
    assert out.utility_pred.shape == (8, 4)
    assert out.belief_logits.shape == (8, 52, 3)
    assert torch.allclose(out.utility_pred, base_u, atol=1e-6)

    # Unfrozen direct utility residual breaks the 144-bucket conditional independence floor!
    with torch.no_grad():
        student.util_res_out.bias.copy_(torch.tensor([-5.0, 1.5, 1.5, 1.5]))
    out_shifted = student(
        dense_208,
        sparse_106,
        tac_24,
        trick_rel_sparse=trick_rel,
        score_ctx=t_inp.score_ctx,
        base_u=base_u,
        legal_mask=t_inp.legal_mask,
        domain_mask=t_inp.domain_mask,
    )
    assert (out_shifted.utility_pred[:, 0] < 0.01).all(), "residual must break the 0.6227 factored floor"
    assert torch.allclose(out_shifted.utility_pred.sum(dim=-1), torch.ones(8), atol=1e-6)

    # QAT mode forward & backward (step 0: util_res_out gets grad; after 1 step util_res_h gets grad too)
    student.qat = True
    opt = torch.optim.SGD(student.parameters(), lr=0.05)
    target_u = torch.tensor([[0.05, 0.45, 0.30, 0.20]]).expand(8, 4)
    for step_i in range(2):
        opt.zero_grad()
        out_qat = student(
            dense_208,
            sparse_106,
            tac_24,
            trick_rel_sparse=trick_rel,
            score_ctx=t_inp.score_ctx,
            base_u=base_u,
            legal_mask=t_inp.legal_mask,
            domain_mask=t_inp.domain_mask,
        )
        loss = (
            out_qat.policy_logits.square().mean()
            + out_qat.value_logits.square().mean()
            + (out_qat.utility_pred - target_u).square().mean()
            + out_qat.belief_logits.square().mean()
        )
        loss.backward()
        for name, p in student.named_parameters():
            assert p.grad is not None, f"missing grad on {name}"
            assert torch.isfinite(p.grad).all(), f"non-finite grad on {name}"
        assert student.util_res_out.weight.grad.abs().sum() > 0.0
        if step_i == 1:
            assert student.bag.weight.grad[:PLAY_BAG_ROWS].abs().sum() > 0.0
            assert student.trick_bag.weight.grad[: v4.TRICK_REL_BAG_ROWS].abs().sum() > 0.0
            assert student.util_res_h.weight.grad.abs().sum() > 0.0
        opt.step()

    # Warm-start from v3 PlayNetGPU
    v3_net = PlayNetGPU(arch="v3", with_aux=False)
    student2 = v4.PlayNetV4Student(v4.V4StudentConfig())
    student2.warm_start_from_v3(v3_net)
    assert torch.equal(student2.bag.weight[:PLAY_BAG_ROWS], v3_net.bag.weight[:PLAY_BAG_ROWS])
    assert torch.equal(student2.bag.weight[PLAY_BAG_ROWS], torch.zeros(256))
    assert torch.equal(student2.value.weight, v3_net.value.weight)

    # IHBN INT8 descriptor export integrity
    descs = student2.build_ihbn_v4_descriptors()
    assert len(descs) == 11
    assert descs[0]["op"] == ihbn_mod.OP_EMBED_BAG and descs[0]["q"].shape == (PLAY_BAG_ROWS, 256)
    assert descs[1]["op"] == ihbn_mod.OP_EMBED_BAG and descs[1]["q"].shape == (v4.TRICK_REL_BAG_ROWS, 64)
    for d in descs[2:]:
        assert d["op"] == ihbn_mod.OP_AFFINE
    for d in descs:
        assert d["q"].dtype == np.int8
        assert np.all(np.isfinite(d["scales"])) and np.all(d["scales"] > 0)
        assert np.all(np.isfinite(d["biases"]))


# ---------------------------------------------------------------------------
# 3. Masking & Strict Structural Invariances
# ---------------------------------------------------------------------------


def test_legal_and_domain_masking_invariances():
    torch.manual_seed(4)
    B = 8
    logits = torch.randn(B, 52)
    legal = torch.zeros(B, 52, dtype=torch.bool)
    legal[:, [3, 17, 42]] = True

    masked = v4.mask_policy_logits(logits, legal)
    probs = F.softmax(masked, dim=-1)
    assert torch.allclose(probs[:, ~legal[0]], torch.zeros(B, 49), atol=1e-7)
    assert torch.allclose(probs.sum(dim=-1), torch.ones(B), atol=1e-6)

    # Perturbing illegal logits must NOT change legal probabilities
    logits2 = logits.clone()
    logits2[:, ~legal[0]] += 123.45
    probs2 = F.softmax(v4.mask_policy_logits(logits2, legal), dim=-1)
    assert torch.allclose(probs, probs2, atol=1e-7)

    # Belief domain masking: impossible owners get 0 prob; all-False rows remain finite
    b_logits = torch.randn(B, 52, 3)
    dom = torch.zeros(B, 52, 3, dtype=torch.bool)
    dom[:, 0:10, 0] = True
    dom[:, 0:10, 2] = True  # opp 1 is void -> must get 0.0 prob!
    # cards 10..51 are all-False (played or in hand)
    b_masked = v4.mask_belief_logits(b_logits, dom)
    b_probs = F.softmax(b_masked, dim=-1)
    assert torch.isfinite(b_probs).all()
    assert torch.allclose(b_probs[:, 0:10, 1], torch.zeros(B, 10), atol=1e-7)
    assert torch.allclose(b_probs[:, 0:10, :].sum(dim=-1), torch.ones(B, 10), atol=1e-6)


def test_history_padding_and_seat_rotation_invariance():
    """Verify:
    1) Arbitrary noise in padded history slots (`hist_valid == False`) has 0.0 effect.
    2) Rotating all 4 absolute seats `(0,1,2,3)` yields identical relative-seat outputs (0.0 diff).
    """
    torch.manual_seed(5)
    cfg = v4.V4TeacherConfig(d_model=128, n_heads=4, d_ff=256, n_hist_layers=2, n_card_layers=2, utility_hidden=64)
    teacher = v4.PlayBeliefTransformerV4(cfg).eval()
    student = v4.PlayNetV4Student(v4.V4StudentConfig()).eval()

    state = _make_game_batch(batch_size=4, plies=17, seed=88)
    d208, s106, tac24, _ = encode_play_obs_gpu(state)
    t_inp, tr_sp = v4.extract_v4_teacher_inputs_from_state(state, tactical_24=tac24)

    with torch.no_grad():
        out_ref = teacher(t_inp)

        # (A) Corrupt padded history slots with arbitrary out-of-range / random garbage
        corrupt_inp = v4.V4TeacherInputs(
            card_bin=t_inp.card_bin,
            domain_mask=t_inp.domain_mask,
            card_played_actor=t_inp.card_played_actor,
            card_played_trick=t_inp.card_played_trick,
            card_played_pos=t_inp.card_played_pos,
            hist_card=torch.where(t_inp.hist_valid, t_inp.hist_card, torch.randint(0, 52, t_inp.hist_card.shape)),
            hist_actor=torch.where(t_inp.hist_valid, t_inp.hist_actor, torch.randint(0, 4, t_inp.hist_actor.shape)),
            hist_trick=torch.where(t_inp.hist_valid, t_inp.hist_trick, torch.randint(0, 13, t_inp.hist_trick.shape)),
            hist_pos=torch.where(t_inp.hist_valid, t_inp.hist_pos, torch.randint(0, 4, t_inp.hist_pos.shape)),
            hist_flags=torch.where(t_inp.hist_valid.unsqueeze(-1), t_inp.hist_flags, torch.randn_like(t_inp.hist_flags) * 99.0),
            hist_valid=t_inp.hist_valid,
            global_feats=t_inp.global_feats,
            score_ctx=t_inp.score_ctx,
            legal_mask=t_inp.legal_mask,
            tactical_24=t_inp.tactical_24,
            base_u=t_inp.base_u,
        )
        out_corrupt = teacher(corrupt_inp)
        assert torch.allclose(out_ref.policy_logits, out_corrupt.policy_logits, atol=1e-6)
        assert torch.allclose(out_ref.value_logits, out_corrupt.value_logits, atol=1e-6)
        assert torch.allclose(out_ref.utility_pred, out_corrupt.utility_pred, atol=1e-6)
        assert torch.allclose(out_ref.belief_logits, out_corrupt.belief_logits, atol=1e-6)

        # (B) Absolute seat rotation invariance for shifts 1, 2, 3
        s_ref = student(
            d208, s106, tac24,
            trick_rel_sparse=tr_sp, score_ctx=t_inp.score_ctx,
            legal_mask=t_inp.legal_mask, domain_mask=t_inp.domain_mask,
        )
        for shift in (1, 2, 3):
            rot_state = _rotate_state_seats(state, shift)
            rd208, rs106, rtac24, _ = encode_play_obs_gpu(rot_state)
            rt_inp, rtr_sp = v4.extract_v4_teacher_inputs_from_state(rot_state, tactical_24=rtac24)
            out_rot = teacher(rt_inp)
            s_rot = student(
                rd208, rs106, rtac24,
                trick_rel_sparse=rtr_sp, score_ctx=rt_inp.score_ctx,
                legal_mask=rt_inp.legal_mask, domain_mask=rt_inp.domain_mask,
            )
            assert torch.allclose(out_ref.policy_logits, out_rot.policy_logits, atol=1e-5)
            assert torch.allclose(out_ref.value_logits, out_rot.value_logits, atol=1e-5)
            assert torch.allclose(out_ref.belief_logits, out_rot.belief_logits, atol=1e-5)
            assert torch.allclose(s_ref.policy_logits, s_rot.policy_logits, atol=1e-5)
            assert torch.allclose(s_ref.value_logits, s_rot.value_logits, atol=1e-5)
            assert torch.allclose(s_ref.belief_logits, s_rot.belief_logits, atol=1e-5)


def test_utility_compose_logit_mode_pairwise():
    """Verify `mode='logit'` preserves PlayOK75 pairwise U01 (sum == 2.0) when residual == 0."""
    base_pairwise = torch.tensor([[1.0, 2.0 / 3.0, 1.0 / 3.0, 0.0], [0.8, 0.6, 0.4, 0.2]])
    zero_res = torch.zeros_like(base_pairwise)
    pred = v4.compose_utility_residual(zero_res, base_u=base_pairwise, mode="logit", eps=1e-6)
    assert torch.allclose(pred, base_pairwise.clamp(1e-6, 1.0 - 1e-6), atol=1e-5)


# ---------------------------------------------------------------------------
# 4. Exact Distillation Loss Tests
# ---------------------------------------------------------------------------


def test_distillation_loss_shapes_zero_kl_and_backprop():
    torch.manual_seed(6)
    cfg_t = v4.V4TeacherConfig(d_model=128, n_heads=4, d_ff=256, n_hist_layers=1, n_card_layers=2, utility_hidden=64)
    teacher = v4.PlayBeliefTransformerV4(cfg_t)
    student = v4.PlayNetV4Student(v4.V4StudentConfig())
    criterion = v4.DistillationLossV4()

    state = _make_game_batch(batch_size=8, plies=20, seed=314)
    d208, s106, tac24, _ = encode_play_obs_gpu(state)
    octx = outcome_context_gpu(state)
    th_rel, tq_rel, target_u01, target_owner = _complete_hand_targets(state)

    base_u = torch.full((8, 4), 0.25)
    t_inp, tr_sp = v4.extract_v4_teacher_inputs_from_state(state, tactical_24=tac24, base_u=base_u)

    t_out = teacher(t_inp)
    s_out = student(
        d208,
        s106,
        tac24,
        trick_rel_sparse=tr_sp,
        score_ctx=t_inp.score_ctx,
        base_u=base_u,
        legal_mask=t_inp.legal_mask,
        domain_mask=t_inp.domain_mask,
    )

    sample_w = torch.tensor([3.0, 3.0, 1.0, 1.0, 3.0, 1.0, 1.0, 3.0])
    losses = criterion(
        s_out,
        t_out,
        t_inp.legal_mask,
        domain_mask=t_inp.domain_mask,
        outcome_ctx=octx,
        target_hearts=th_rel,
        target_queen=tq_rel,
        target_u01=target_u01,
        target_owner=target_owner,
        sample_weight=sample_w,
    )

    expected_keys = {"total", "policy_kl", "value_nll", "value_kl", "utility_mse", "belief_nll", "belief_kl"}
    assert set(losses.keys()) == expected_keys
    for k, val in losses.items():
        assert val.shape == (), f"{k} must be scalar, got {val.shape}"
        assert torch.isfinite(val), f"{k} is non-finite: {val}"
        assert val.item() >= -1e-6, f"{k} must be non-negative, got {val.item()}"

    # Exact zero KL when student == teacher
    self_losses = criterion(
        t_out,
        t_out,
        t_inp.legal_mask,
        domain_mask=t_inp.domain_mask,
    )
    assert self_losses["policy_kl"].item() < 1e-6
    assert self_losses["value_kl"].item() < 1e-6
    assert self_losses["utility_mse"].item() < 1e-7
    assert self_losses["belief_kl"].item() < 1e-6

    # Backprop into student ONLY (teacher parameters receive NO gradient from distillation loss)
    losses["total"].backward()
    for p in teacher.parameters():
        assert p.grad is None, "distillation loss must detach teacher outputs"
    for name, p in student.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"bad student grad on {name}"
    assert student.l1.weight.grad.abs().sum() > 0.0
    assert student.util_res_out.weight.grad.abs().sum() > 0.0
    assert student.belief.weight.grad.abs().sum() > 0.0


def test_distillation_loss_forced_single_legal_turn_is_zero():
    """On trick 0 lead (only 2C legal), Policy KL must be exact 0.0 with finite gradients."""
    state = _make_game_batch(batch_size=4, plies=0, seed=9)
    d208, s106, tac24, _ = encode_play_obs_gpu(state)
    t_inp, tr_sp = v4.extract_v4_teacher_inputs_from_state(state, tactical_24=tac24)

    cfg_t = v4.V4TeacherConfig(d_model=128, n_heads=4, d_ff=256, n_hist_layers=1, n_card_layers=1, utility_hidden=64)
    teacher = v4.PlayBeliefTransformerV4(cfg_t)
    student = v4.PlayNetV4Student(v4.V4StudentConfig())
    criterion = v4.DistillationLossV4()

    t_out = teacher(t_inp)
    s_out = student(
        d208, s106, tac24, trick_rel_sparse=tr_sp, score_ctx=t_inp.score_ctx,
        legal_mask=t_inp.legal_mask, domain_mask=t_inp.domain_mask,
    )
    losses = criterion(s_out, t_out, t_inp.legal_mask, domain_mask=t_inp.domain_mask)
    assert losses["policy_kl"].item() == 0.0
    assert torch.isfinite(losses["total"])


# ---------------------------------------------------------------------------
# 5. Parameter Counts, FLOPs & CPU Latency Budget Verification
# ---------------------------------------------------------------------------


def test_default_param_counts_flops_and_cpu_latency_budget():
    teacher = v4.PlayBeliefTransformerV4(v4.V4TeacherConfig())
    student = v4.PlayNetV4Student(v4.V4StudentConfig()).eval()

    t_params = v4.count_parameters(teacher)
    s_params = v4.count_parameters(student)
    s_ihbn_bytes = student.ihbn_v4_size_bytes()

    # Teacher ~6.5M params; Student ~4.0M params (~4.0 MB INT8 .ihbn)
    assert 5_500_000 < t_params < 7_500_000, f"unexpected teacher params: {t_params}"
    assert 3_800_000 < s_params < 4_200_000, f"unexpected student params: {s_params}"
    assert 3_800_000 < s_ihbn_bytes < 4_300_000, f"unexpected student ihbn size: {s_ihbn_bytes}"

    flops_mid = v4.estimate_teacher_flops(teacher.cfg, hist_len=26)
    budget = v4.estimate_student_budget(student.cfg)
    assert flops_mid["fwd_mflops"] > 0.0
    assert flops_mid["h100_train_pos_per_sec_35pct_mfu"] > 100_000.0
    assert budget["est_rust_neon_ms"] < 0.1
    assert budget["est_rust_avx2_ms"] < 0.1

    # Single-position PyTorch CPU latency check (well under 1.5 ms budget even in FP32 Python!)
    state = _make_game_batch(batch_size=1, plies=24, seed=123)
    d208, s106, tac24, _ = encode_play_obs_gpu(state)
    t_inp, tr_sp = v4.extract_v4_teacher_inputs_from_state(state, tactical_24=tac24)

    with torch.no_grad():
        for _ in range(10):  # warmup
            student(d208, s106, tac24, trick_rel_sparse=tr_sp, score_ctx=t_inp.score_ctx)
        iters = 100
        t0 = time.perf_counter()
        for _ in range(iters):
            student(d208, s106, tac24, trick_rel_sparse=tr_sp, score_ctx=t_inp.score_ctx)
        avg_ms = (time.perf_counter() - t0) * 1e3 / iters
    assert avg_ms < 1.5, f"PyTorch CPU single-eval latency {avg_ms:.3f} ms exceeded 1.5 ms budget"
