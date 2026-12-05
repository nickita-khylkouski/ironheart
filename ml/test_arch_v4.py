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


# ---------------------------------------------------------------------------
# 6. Challenger Architectures (V4A vs V4B vs V4C): Zero-Leakage, Grads, DDP, Symmetry
# ---------------------------------------------------------------------------


def _swap_cd_inputs(inp: v4.V4TeacherInputs) -> v4.V4TeacherInputs:
    """Swap Clubs (suit 0, cards 0..12) <-> Diamonds (suit 1, cards 13..25) in V4TeacherInputs."""
    B = inp.card_bin.shape[0]
    cd_perm = torch.cat([torch.arange(13, 26), torch.arange(0, 13), torch.arange(26, 52)], dim=0)
    # Lookup table for card indices in 0..51 (52=pad stays 52)
    card_lut = torch.cat([cd_perm, torch.tensor([52], dtype=torch.long)], dim=0)

    # Swap voids_rel [13..29) (4 seats x 4 suits) and my_suit_cnt [41..45) (4 suits) in global_feats
    g = inp.global_feats.clone()
    suit_perm = torch.tensor([1, 0, 2, 3], dtype=torch.long)
    voids = g[:, 13:29].view(B, 4, 4)[:, :, suit_perm].reshape(B, 16)
    g[:, 13:29] = voids
    g[:, 41:45] = g[:, 41:45][:, suit_perm]

    return v4.V4TeacherInputs(
        card_bin=inp.card_bin[:, cd_perm, :].clone(),
        domain_mask=inp.domain_mask[:, cd_perm, :].clone(),
        card_played_actor=inp.card_played_actor[:, cd_perm].clone(),
        card_played_trick=inp.card_played_trick[:, cd_perm].clone(),
        card_played_pos=inp.card_played_pos[:, cd_perm].clone(),
        hist_card=card_lut[inp.hist_card.clamp(0, 52)],
        hist_actor=inp.hist_actor.clone(),
        hist_trick=inp.hist_trick.clone(),
        hist_pos=inp.hist_pos.clone(),
        hist_flags=inp.hist_flags.clone(),
        hist_valid=inp.hist_valid.clone(),
        global_feats=g,
        score_ctx=inp.score_ctx.clone(),
        legal_mask=inp.legal_mask[:, cd_perm].clone(),
        tactical_24=inp.tactical_24[:, cd_perm, :].clone() if inp.tactical_24 is not None else None,
        base_u=inp.base_u.clone() if inp.base_u is not None else None,
    )


@pytest.mark.parametrize("variant", ["V4A", "V4B", "V4C"])
def test_variants_shapes_grads_ddp_ply0_and_bf16(variant: str):
    """Verify V4A/V4B/V4C forward, backward, optional pass head, ply-0 safety, BF16, & zero unused params (DDP)."""
    import arch_v4_variants as v4v

    torch.manual_seed(11)
    model = v4v.build_v4_model(variant, d_model=128, n_heads=2, with_pass_head=True)

    # (1) Mid-hand forward + backward + DDP zero-unused-parameter check
    state = _make_game_batch(batch_size=4, plies=19, seed=101)
    _, _, tac24, _ = encode_play_obs_gpu(state)
    base_u = torch.full((4, 4), 0.25)
    t_inp, _ = v4.extract_v4_teacher_inputs_from_state(state, tactical_24=tac24, base_u=base_u)

    out = model(t_inp)
    assert out.policy_logits.shape == (4, 52)
    assert out.masked_policy_logits.shape == (4, 52)
    assert out.value_logits.shape == (4, 149)
    assert out.utility_residual.shape == (4, 4)
    assert out.utility_pred.shape == (4, 4)
    assert out.belief_logits.shape == (4, 52, 3)
    assert out.masked_belief_logits.shape == (4, 52, 3)
    assert out.pass_logits is not None and out.pass_logits.shape == (4, 52)

    for t in (
        out.policy_logits, out.masked_policy_logits, out.value_logits,
        out.utility_residual, out.utility_pred, out.belief_logits,
        out.masked_belief_logits, out.pass_logits,
    ):
        assert torch.isfinite(t).all()
    assert torch.allclose(out.utility_pred, base_u, atol=1e-6)

    # policy_only fast path
    out_p = model(t_inp, policy_only=True)
    assert out_p.value_logits is None and out_p.belief_logits is None and out_p.pass_logits is None
    assert torch.allclose(out_p.policy_logits, out.policy_logits, atol=1e-5)

    # Backward: EVERY trainable parameter must receive a finite gradient (DDP find_unused_parameters=False!)
    target_u = torch.tensor([[0.10, 0.40, 0.30, 0.20]]).expand(4, 4)
    loss = (
        out.policy_logits.square().mean()
        + out.value_logits.square().mean()
        + (out.utility_pred - target_u).square().mean()
        + out.belief_logits.square().mean()
        + out.pass_logits.square().mean()
    )
    loss.backward()
    missing = [n for n, p in model.named_parameters() if p.requires_grad and p.grad is None]
    assert not missing, f"{variant} has unused parameters (breaks DDP): {missing}"
    for n, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"{variant} non-finite grad on {n}"

    # (2) Empty history (ply 0, L=0) must be finite in forward & backward
    model.zero_grad(set_to_none=True)
    st0 = _make_game_batch(batch_size=4, plies=0, seed=7)
    t_inp0, _ = v4.extract_v4_teacher_inputs_from_state(st0)
    out0 = model(t_inp0)
    assert torch.isfinite(out0.policy_logits).all()
    assert torch.isfinite(out0.belief_logits).all()
    assert torch.isfinite(out0.utility_pred).all()
    (out0.policy_logits.sum() + out0.value_logits.sum() + out0.utility_pred.sum() + out0.belief_logits.sum() + out0.pass_logits.sum()).backward()
    for p in model.parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all()

    # (3) BF16 autocast forward
    model.eval()
    with torch.no_grad(), torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        out_bf = model(t_inp)
    assert torch.isfinite(out_bf.policy_logits).all()
    assert torch.isfinite(out_bf.belief_logits).all()
    assert torch.isfinite(out_bf.utility_pred).all()


@pytest.mark.parametrize("variant", ["V4A", "V4B", "V4C"])
def test_variants_strict_zero_information_leakage_padding_and_seat_rotation(variant: str):
    """Strict zero-leakage test:
    1) Adversarially reassigning ALL hidden unseen opponent cards in `GPUHeartsState` must leave
       extracted public inputs AND all model outputs BIT-IDENTICAL.
    2) Corrupting padded history slots (`hist_valid == False`) has 0.0 effect.
    3) Rotating all 4 absolute seats yields identical relative-seat outputs.
    """
    from dataclasses import replace
    import arch_v4_variants as v4v

    torch.manual_seed(22)
    model = v4v.build_v4_model(variant, d_model=128, n_heads=2, with_pass_head=True).eval()

    state = _make_game_batch(batch_size=4, plies=17, seed=88)
    _, _, tac24, _ = encode_play_obs_gpu(state)
    t_inp, _ = v4.extract_v4_teacher_inputs_from_state(state, tactical_24=tac24)

    # (1) Adversarial hidden-card permutation among opponents (leave public state & acting hand untouched)
    adv_hands = state.hands.clone()
    adv_owner = state.card_owner_abs.clone()
    for b in range(state.batch_size):
        my = int(state.current_actor[b].item())
        opp_seats = [(my + k) & 3 for k in (1, 2, 3)]
        # Collect all unseen opponent cards in this row and rotate their owners cyclically!
        unseen_cards = ((~state.hands[b, my]) & (~state.played_bool[b])).nonzero(as_tuple=False).ravel()
        for c in unseen_cards.tolist():
            old_own = int(state.card_owner_abs[b, c].item())
            assert old_own in opp_seats
            new_own = opp_seats[(opp_seats.index(old_own) + 1) % 3]
            adv_hands[b, old_own, c] = False
            adv_hands[b, new_own, c] = True
            adv_owner[b, c] = new_own
    adv_state = replace(state, hands=adv_hands, card_owner_abs=adv_owner)
    _, _, adv_tac24, _ = encode_play_obs_gpu(adv_state)
    adv_inp, _ = v4.extract_v4_teacher_inputs_from_state(adv_state, tactical_24=adv_tac24)

    # Input tensors must be bit-identical
    assert torch.equal(t_inp.card_bin, adv_inp.card_bin)
    assert torch.equal(t_inp.domain_mask, adv_inp.domain_mask)
    assert torch.equal(t_inp.hist_card, adv_inp.hist_card)
    assert torch.equal(t_inp.global_feats, adv_inp.global_feats)

    with torch.no_grad():
        out_ref = model(t_inp)
        out_adv = model(adv_inp)
        assert torch.equal(out_ref.policy_logits, out_adv.policy_logits)
        assert torch.equal(out_ref.value_logits, out_adv.value_logits)
        assert torch.equal(out_ref.utility_pred, out_adv.utility_pred)
        assert torch.equal(out_ref.belief_logits, out_adv.belief_logits)
        assert torch.equal(out_ref.pass_logits, out_adv.pass_logits)

        # (2) Corrupt padded history slots with arbitrary garbage -> exact 0.0 effect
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
        out_corrupt = model(corrupt_inp)
        assert torch.allclose(out_ref.policy_logits, out_corrupt.policy_logits, atol=1e-6)
        assert torch.allclose(out_ref.value_logits, out_corrupt.value_logits, atol=1e-6)
        assert torch.allclose(out_ref.utility_pred, out_corrupt.utility_pred, atol=1e-6)
        assert torch.allclose(out_ref.belief_logits, out_corrupt.belief_logits, atol=1e-6)
        assert torch.allclose(out_ref.pass_logits, out_corrupt.pass_logits, atol=1e-6)

        # (3) Seat rotation invariance (shifts 1, 2, 3)
        for shift in (1, 2, 3):
            rot_st = _rotate_state_seats(state, shift)
            _, _, rtac24, _ = encode_play_obs_gpu(rot_st)
            rt_inp, _ = v4.extract_v4_teacher_inputs_from_state(rot_st, tactical_24=rtac24)
            out_rot = model(rt_inp)
            assert torch.allclose(out_ref.policy_logits, out_rot.policy_logits, atol=1e-5)
            assert torch.allclose(out_ref.value_logits, out_rot.value_logits, atol=1e-5)
            assert torch.allclose(out_ref.belief_logits, out_rot.belief_logits, atol=1e-5)
            assert torch.allclose(out_ref.pass_logits, out_rot.pass_logits, atol=1e-5)


def test_v4c_exact_cd_suit_equivariance():
    """Verify V4C (`SuitEquivariantAxialHybrid`) is mathematically equivariant under Clubs <-> Diamonds swap."""
    import arch_v4_variants as v4v

    torch.manual_seed(33)
    model = v4v.build_v4_model("V4C", d_model=128, n_heads=2, with_pass_head=True).eval()
    # Non-zero init on relative suit biases & utility head to make sure biases & utility are tested non-trivially!
    with torch.no_grad():
        model.hist_rel_suit_bias.normal_(0.0, 0.3)
        model.cross_rel_suit_bias.normal_(0.0, 0.3)
        model.utility_res_net[-1].weight.normal_(0.0, 0.1)

    state = _make_game_batch(batch_size=4, plies=21, seed=77)
    _, _, tac24, _ = encode_play_obs_gpu(state)
    base_u = torch.tensor([[0.40, 0.25, 0.20, 0.15]]).expand(4, 4)
    t_inp, _ = v4.extract_v4_teacher_inputs_from_state(state, tactical_24=tac24, base_u=base_u)
    swapped_inp = _swap_cd_inputs(t_inp)

    cd_perm = torch.cat([torch.arange(13, 26), torch.arange(0, 13), torch.arange(26, 52)], dim=0)
    with torch.no_grad():
        out_ref = model(t_inp)
        out_swp = model(swapped_inp)

    # Card-level heads MUST swap C <-> D exactly
    assert torch.allclose(out_ref.policy_logits[:, cd_perm], out_swp.policy_logits, atol=1e-5)
    assert torch.allclose(out_ref.belief_logits[:, cd_perm, :], out_swp.belief_logits, atol=1e-5)
    assert torch.allclose(out_ref.pass_logits[:, cd_perm], out_swp.pass_logits, atol=1e-5)
    # Global value & utility heads MUST be strictly invariant under C <-> D swap
    assert torch.allclose(out_ref.value_logits, out_swp.value_logits, atol=1e-5)
    assert torch.allclose(out_ref.utility_residual, out_swp.utility_residual, atol=1e-5)
    assert torch.allclose(out_ref.utility_pred, out_swp.utility_pred, atol=1e-5)


def test_variants_parameter_parity_and_flops():
    """Verify default V4A, V4B, V4C are parameter-matched (~6.4M-7.2M) and compute positive FLOPs."""
    import arch_v4_variants as v4v

    counts = {}
    for name in ("V4A", "V4B", "V4C"):
        m = v4v.build_v4_model(name, d_model=256, n_heads=4)
        n_params = v4.count_parameters(m)
        fl = v4v.estimate_variant_flops(m, hist_len=52)
        counts[name] = (n_params, fl["fwd_mflops"])
        assert 5_800_000 < n_params < 7_600_000, f"{name} params out of parity range: {n_params}"
        assert fl["fwd_mflops"] > 200.0, f"{name} unexpected flops: {fl}"


@pytest.mark.parametrize("variant", ["V4A", "V4B", "V4C"])
def test_variants_hist_all_valid_exact_match(variant: str):
    """Verify `hist_all_valid=True` fast path matches `hist_all_valid=False` to 1e-5 at ply 0 & ply 23."""
    import arch_v4_variants as v4v

    torch.manual_seed(44)
    model = v4v.build_v4_model(variant, d_model=128, n_heads=2, pad_seq_multiple=16).eval()

    for ply in (0, 23):
        st = _make_game_batch(batch_size=4, plies=ply, seed=50 + ply)
        _, _, tac24, _ = encode_play_obs_gpu(st)
        t_ref, _ = v4.extract_v4_teacher_inputs_from_state(st, tactical_24=tac24)
        t_fast = v4.V4TeacherInputs(
            card_bin=t_ref.card_bin,
            domain_mask=t_ref.domain_mask,
            card_played_actor=t_ref.card_played_actor,
            card_played_trick=t_ref.card_played_trick,
            card_played_pos=t_ref.card_played_pos,
            hist_card=t_ref.hist_card[:, :ply],
            hist_actor=t_ref.hist_actor[:, :ply],
            hist_trick=t_ref.hist_trick[:, :ply],
            hist_pos=t_ref.hist_pos[:, :ply],
            hist_flags=t_ref.hist_flags[:, :ply],
            hist_valid=t_ref.hist_valid[:, :ply],
            global_feats=t_ref.global_feats,
            score_ctx=t_ref.score_ctx,
            legal_mask=t_ref.legal_mask,
            tactical_24=t_ref.tactical_24,
            base_u=t_ref.base_u,
            hist_all_valid=True,
        )
        with torch.no_grad():
            o_ref = model(t_ref)
            o_fast = model(t_fast)
        assert torch.allclose(o_ref.policy_logits, o_fast.policy_logits, atol=1e-4)
        assert torch.allclose(o_ref.value_logits, o_fast.value_logits, atol=1e-4)
        assert torch.allclose(o_ref.belief_logits, o_fast.belief_logits, atol=1e-4)


def test_configure_h100_sdpa_safe_and_idempotent():
    """Verify `configure_h100_sdpa_for_short_seq()` is cleanly exported, idempotent, and safe on CPU/CUDA."""
    from arch_v4_transformer import configure_h100_sdpa_for_short_seq

    configure_h100_sdpa_for_short_seq()
    configure_h100_sdpa_for_short_seq()


def test_v4c_d384_flagship_v12_integration():
    """Verify flagship V4C (D=384, h=6, dropout=0.08, pad_seq_multiple=16) integrates with v12_online_train."""
    import v12_online_train as v12

    torch.manual_seed(55)
    model, meta = v12.build_v12_model(
        "v4c", d_model=384, n_heads=6, dropout=0.08, pad_seq_multiple=16
    )
    assert meta["arch"] == "v4c"
    assert meta["class"] == "SuitEquivariantAxialHybrid"
    assert meta["config"]["d_model"] == 384
    assert meta["config"]["n_heads"] == 6
    assert meta["config"]["d_ff"] == 960
    assert abs(meta["config"]["dropout"] - 0.08) < 1e-9
    assert meta["config"]["pad_seq_multiple"] == 16
    assert 15_000_000 < meta["params"] < 17_000_000
    assert 4_000.0 < meta["train_mflops"] < 6_000.0

    # Round-trip reload from saved arch_meta["config"] (as used by export/resume loaders)
    model_rt, meta_rt = v12.build_v12_model("v4c", **meta["config"])
    assert meta_rt["params"] == meta["params"]
    model_rt.load_state_dict(model.state_dict(), strict=True)

    # Train-mode forward/backward (with dropout=0.08 active!) + policy_only + eval hist_all_valid parity
    st = _make_game_batch(batch_size=2, plies=19, seed=108)
    _, _, tac24, _ = encode_play_obs_gpu(st)
    t_inp, _ = v4.extract_v4_teacher_inputs_from_state(st, tactical_24=tac24)

    model.train()
    out_tr = v12.normalize_v4_output(model(t_inp, policy_only=False))
    loss = (
        out_tr.policy_logits.square().mean()
        + out_tr.value_logits.square().mean()
        + out_tr.utility_pred.square().mean()
        + out_tr.belief_logits.square().mean()
    )
    loss.backward()
    for name, p in model.named_parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all(), f"missing/non-finite grad: {name}"

    model.eval()
    with torch.no_grad():
        out_pol = v12.normalize_v4_output(model(t_inp, policy_only=True))
        out_full = v12.normalize_v4_output(model(t_inp, policy_only=False))
        assert torch.allclose(out_pol.policy_logits, out_full.policy_logits, atol=1e-5)

        t_fast = v4.V4TeacherInputs(
            card_bin=t_inp.card_bin,
            domain_mask=t_inp.domain_mask,
            card_played_actor=t_inp.card_played_actor,
            card_played_trick=t_inp.card_played_trick,
            card_played_pos=t_inp.card_played_pos,
            hist_card=t_inp.hist_card[:, :19],
            hist_actor=t_inp.hist_actor[:, :19],
            hist_trick=t_inp.hist_trick[:, :19],
            hist_pos=t_inp.hist_pos[:, :19],
            hist_flags=t_inp.hist_flags[:, :19],
            hist_valid=t_inp.hist_valid[:, :19],
            global_feats=t_inp.global_feats,
            score_ctx=t_inp.score_ctx,
            legal_mask=t_inp.legal_mask,
            tactical_24=t_inp.tactical_24,
            base_u=t_inp.base_u,
            hist_all_valid=True,
        )
        out_fast = v12.normalize_v4_output(model(t_fast, policy_only=False))
        assert torch.allclose(out_full.policy_logits, out_fast.policy_logits, atol=1e-4)
        assert torch.allclose(out_full.belief_logits, out_fast.belief_logits, atol=1e-4)


# ---------------------------------------------------------------------------
# 7. Phase 0C-1 P0-1 & P0-5 Parity Tests (v13 live base_u, 2*tanh, is_2c_active, abs_gap, trick_rel[1024..1600))
# ---------------------------------------------------------------------------


def test_p0_1_v13_live_base_u_2tanh_clamp_and_v12_backward_compat():
    """Verify P0-1:
    - util_res_flags=1 clamps raw utility residual with 2.0*tanh and injects detached live base_u
      into both score_ctx[:, :4] and compose_utility_residual.
    - util_res_flags=0 preserves legacy unclamped v12 behavior identically.
    """
    import arch_v4_variants as v4v

    torch.manual_seed(77)
    st = _make_game_batch(batch_size=4, plies=19, seed=101)
    _, _, tac24, _ = encode_play_obs_gpu(st)
    static_base_u = torch.full((4, 4), 0.25)
    t_inp, _ = v4.extract_v4_teacher_inputs_from_state(st, tactical_24=tac24, base_u=static_base_u, v13_mode=True)

    # (1) Legacy v12 (util_res_flags=0) is NOT 2*tanh clamped
    m_v12 = v4v.build_v4_model("V4C", d_model=64, n_heads=2, util_res_flags=0, grid_feat_dim=19)
    with torch.no_grad():
        m_v12.utility_res_net[-1].bias.fill_(10.0)
    out_v12 = m_v12(t_inp)
    assert float(out_v12.utility_residual.abs().min().item()) > 5.0

    # (2) v13 (util_res_flags=1) strictly clamps residual to (-2.0, +2.0) via 2*tanh
    m_v13 = v4v.build_v4_model("V4C", d_model=64, n_heads=2, util_res_flags=1, grid_feat_dim=20)
    with torch.no_grad():
        m_v13.utility_res_net[-1].weight.normal_(0.0, 0.2)
        m_v13.utility_res_net[-1].bias.copy_(torch.tensor([25.0, -25.0, 12.0, -12.0]))

    live_u_a = torch.tensor([[0.60, 0.20, 0.15, 0.05]]).expand(4, 4).clone()
    live_u_b = torch.tensor([[0.05, 0.15, 0.20, 0.60]]).expand(4, 4).clone()
    seen_requires_grad: list[bool] = []

    def _cb_a(val_logits: torch.Tensor) -> torch.Tensor:
        seen_requires_grad.append(bool(val_logits.requires_grad))
        return live_u_a

    def _cb_b(val_logits: torch.Tensor) -> torch.Tensor:
        return live_u_b

    out_a = m_v13(t_inp, base_u_fn=_cb_a)

    assert seen_requires_grad == [False], "base_u_fn must receive detached value_logits"
    assert float(out_a.utility_residual.abs().max().item()) <= 2.0 + 1e-6
    assert float(out_a.utility_residual.abs().min().item()) > 1.9
    expected_pred_a = v4.compose_utility_residual(out_a.utility_residual, live_u_a, mode="simplex")
    assert torch.allclose(out_a.utility_pred, expected_pred_a, atol=1e-6)

    # Backprop flows into utility_res_net with finite grads
    out_a.utility_pred.square().mean().backward()
    assert m_v13.utility_res_net[-1].weight.grad is not None
    assert torch.isfinite(m_v13.utility_res_net[-1].weight.grad).all()

    # In unsaturated regime, changing live base_u changes utility_residual via score_ctx[:, :4]
    with torch.no_grad():
        m_v13.utility_res_net[-1].bias.zero_()
        out_u1 = m_v13(t_inp, base_u_fn=_cb_a)
        out_u2 = m_v13(t_inp, base_u_fn=_cb_b)
    assert not torch.allclose(out_u1.utility_residual, out_u2.utility_residual, atol=1e-4)

    # (3) Student with util_res_flags=1 also enforces 2*tanh clamp & live base_u_fn
    d208, s106, tac24, _ = encode_play_obs_gpu(st)
    _, tr_sp = v4.extract_v4_teacher_inputs_from_state(st, tactical_24=tac24, base_u=static_base_u, v13_mode=True)
    stu = v4.PlayNetV4Student(v4.V4StudentConfig(util_res_flags=1))
    with torch.no_grad():
        stu.util_res_out.bias.copy_(torch.tensor([30.0, -30.0, 0.0, 0.0]))
    sout = stu(
        d208, s106, tac24,
        trick_rel_sparse=tr_sp,
        score_ctx=t_inp.score_ctx,
        base_u=static_base_u,
        base_u_fn=_cb_a,
        legal_mask=t_inp.legal_mask,
        domain_mask=t_inp.domain_mask,
    )
    assert float(sout.utility_residual.abs().max().item()) <= 2.0 + 1e-6
    assert torch.allclose(
        sout.utility_pred,
        v4.compose_utility_residual(sout.utility_residual, live_u_a, mode="simplex"),
        atol=1e-6,
    )


def test_p0_5_v4c_is_2c_active_abs_gap_pass_masking_and_trick_rel_1024_1600():
    """Verify P0-5:
    - V4C channel 19 (`is_2c_active`) is active ONLY on trick 0 for card 2C, preserving exact C<->D
      equivariance on trick >= 1 while distinguishing 2C on trick 0.
    - `v13_mode=True` populates `abs_gap` in `score_ctx[:, 8:12]` (not redundant `-rel_s`).
    - `trick_rel_sparse` populates the `[1024..1600)` interaction/void/penalty-dump range.
    - Per-row Tensor `out_known`/`in_known` masks pass visibility selectively per row.
    """
    import arch_v4_variants as v4v

    torch.manual_seed(91)
    m_v4c = v4v.build_v4_model("V4C", d_model=64, n_heads=2, util_res_flags=1, grid_feat_dim=20).eval()
    assert m_v4c.cfg.grid_feat_dim == 20

    # On trick 0 (ply=0): 2C active channel distinguishes Clubs from Diamonds
    st0 = _make_game_batch(batch_size=4, plies=0, seed=13)
    _, _, tac0, _ = encode_play_obs_gpu(st0)
    inp0, _ = v4.extract_v4_teacher_inputs_from_state(st0, tactical_24=tac0, v13_mode=True)
    swp0 = _swap_cd_inputs(inp0)
    cd_perm = torch.cat([torch.arange(13, 26), torch.arange(0, 13), torch.arange(26, 52)], dim=0)
    with torch.no_grad():
        o0 = m_v4c(inp0)
        o0_sw = m_v4c(swp0)
    assert not torch.allclose(o0.policy_logits[:, cd_perm], o0_sw.policy_logits, atol=1e-5)

    # On trick >= 1 (ply=21): is_2c_active == 0 everywhere -> exact C<->D equivariance preserved
    st5 = _make_game_batch(batch_size=4, plies=21, seed=77)
    _, _, tac5, _ = encode_play_obs_gpu(st5)
    inp5, _ = v4.extract_v4_teacher_inputs_from_state(st5, tactical_24=tac5, v13_mode=True)
    swp5 = _swap_cd_inputs(inp5)
    with torch.no_grad():
        o5 = m_v4c(inp5)
        o5_sw = m_v4c(swp5)
    assert torch.allclose(o5.policy_logits[:, cd_perm], o5_sw.policy_logits, atol=1e-5)
    assert torch.allclose(o5.value_logits, o5_sw.value_logits, atol=1e-5)

    # Verify legacy v12 score_ctx[:, 4:8] + score_ctx[:, 8:12] == 1.0 (redundant rel_gap_01 vs rel_s_01),
    # while v13_mode=True replaces it with non-redundant rel_s_01 and abs bust_danger!
    st_mid = _make_game_batch(batch_size=4, plies=28, seed=202)
    st_mid.match_scores.copy_(torch.tensor([[10, 40, 60, 25]] * 4, dtype=torch.long))
    inp_v12, _ = v4.extract_v4_teacher_inputs_from_state(st_mid, v13_mode=False)
    inp_v13, _ = v4.extract_v4_teacher_inputs_from_state(st_mid, v13_mode=True)
    assert torch.allclose(inp_v12.score_ctx[:, 4:8] + inp_v12.score_ctx[:, 8:12], torch.ones(4, 4), atol=1e-6)
    assert not torch.allclose(inp_v13.score_ctx[:, 4:8] + inp_v13.score_ctx[:, 8:12], torch.ones(4, 4), atol=1e-3)
    my_s = st_mid.match_scores[st_mid.b_idx, st_mid.current_actor].float()
    expected_bd0 = 0.5 + 0.5 * torch.tanh((75.0 - my_s - 26.0) / 20.0)
    assert torch.allclose(inp_v13.score_ctx[:, 8], expected_bd0, atol=1e-5)

    # Verify trick_rel_sparse populates [1024..1600) across a batch of late-hand states
    st_late = _make_game_batch(batch_size=32, plies=36, seed=303)
    _, tr_sp_late = v4.extract_v4_teacher_inputs_from_state(st_late, v13_mode=True)
    valid_sp = tr_sp_late[tr_sp_late < v4.TRICK_REL_BAG_ROWS]
    assert int(valid_sp.max().item()) < 1600
    assert int(((valid_sp >= 1024) & (valid_sp < 1600)).sum().item()) > 0, (
        "Expected trick_rel_sparse to populate [1024..1600) range"
    )

    # Verify per-row Tensor out_known / in_known masks pass visibility selectively per row
    ok_mask = torch.tensor([True, False, True, False], dtype=torch.bool)
    ik_mask = torch.tensor([True, False, False, True], dtype=torch.bool)
    inp_m, _ = v4.extract_v4_teacher_inputs_from_state(st5, out_known=ok_mask, in_known=ik_mask, v13_mode=True)
    # card_bin channel 1 = my_out (passed_out), channel 2 = my_in (passed_in)
    assert float(inp_m.card_bin[1, :, 1].sum().item()) == 0.0
    assert float(inp_m.card_bin[1, :, 2].sum().item()) == 0.0
    assert float(inp_m.card_bin[2, :, 2].sum().item()) == 0.0
    assert float(inp_m.card_bin[3, :, 1].sum().item()) == 0.0




