"""Fast CPU regression tests for IronHeart v9 isolated-head H100 recipes."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ihbn as ihbn_mod
import v9_train
from gpu_belief_dp import QS_INDEX
from gpu_env import (
    apply_passes_gpu,
    deal_hands_gpu,
    encode_play_obs_gpu,
    legal_mask_gpu,
    outcome_context_gpu,
    sparse_for_rules_id,
    step_gpu,
)
from gpu_models import frozen_ihbn
from gpu_search import value_head_expected_u01_gpu
from gpu_utility import GPUUtilityTable

ROOT = Path(__file__).resolve().parent.parent


def test_stratified_pass_worlds_balances_qs():
    torch.manual_seed(7)
    dev = torch.device("cpu")
    hands, _, _ = deal_hands_gpu(12, dev, rules_id=3, target_score=75)
    W = 18  # multiple of 3 -> 6/6/6 per opponent when seat 0 lacks Q♠
    worlds = v9_train.deal_stratified_pass_worlds(hands, W).view(12, W, 4, 52)
    # Exact 13 cards per seat and disjoint 52-card partition
    assert (worlds.sum(dim=3) == 13).all()
    assert (worlds.sum(dim=2) == 1).all()
    # Seat 0 unchanged across all worlds
    assert torch.equal(worlds[:, :, 0, :], hands[:, None, 0, :].expand(12, W, 52))
    # For every deal where seat 0 lacks Q♠, seats 1, 2, 3 each hold Q♠ exactly W/3 times!
    no_qs0 = ~hands[:, 0, QS_INDEX]
    assert no_qs0.any()
    qs_counts = worlds[no_qs0, :, 1:, QS_INDEX].sum(dim=1)  # [M, 3]
    assert (qs_counts == W // 3).all(), qs_counts


def test_expected_u01_empty_table_matches_mc_and_has_grads():
    torch.manual_seed(11)
    dev = torch.device("cpu")
    util = GPUUtilityTable().to(dev)
    v6_raw = (ROOT / "models/play.ihbn").read_bytes()
    v6 = frozen_ihbn(v6_raw, dev)

    hands, dirs, scores = deal_hands_gpu(16, dev, rules_id=3, target_score=75)
    state = apply_passes_gpu(hands, dirs, None, scores, rules_id=3, target_score=75)
    for ply in range(32):  # advance to trick 8 empty table!
        legal = legal_mask_gpu(state)
        step_gpu(state, legal.long().argmax(dim=1))

    assert state.trick_len == 0
    d, s, _, _ = encode_play_obs_gpu(state)
    octx = outcome_context_gpu(state)
    val_logits = v6.value_gpu(d, sparse_for_rules_id(s, v6.ihbn_rules_id, 3)).detach().requires_grad_(True)
    actor = state.current_actor
    abs_of_rel = (actor[:, None] + torch.arange(4)[None, :]) & 3
    scores_rel = state.match_scores.gather(1, abs_of_rel)

    u_diff = v9_train.expected_u01_empty_table_gpu(
        val_logits, octx["h"], octx["queen_completed"], scores_rel, util,
        target_score=75, rules_id=3, n_draws=32,
        generator=torch.Generator(device=dev).manual_seed(123),
    )
    u_mc = value_head_expected_u01_gpu(
        val_logits.detach(), octx, state.match_scores, util,
        viewer=actor, n_samples=512, target_score=75, rules_id=3,
        generator=torch.Generator(device=dev).manual_seed(456),
    )
    max_err = (u_diff[:, 0].detach() - u_mc).abs().max().item()
    assert max_err < 0.03, f"expected_u01 mismatch vs MC: max_err={max_err}"

    # Verify non-zero finite gradients flow to val_logits
    u_diff.sum().backward()
    assert val_logits.grad is not None
    assert torch.isfinite(val_logits.grad).all()
    assert val_logits.grad.abs().sum().item() > 0.0


def test_v9_recipes_cpu_smoke():
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        # 1. v9-play-value smoke: verify 0.000000 policy drift vs shipped v6!
        cfg_val = v9_train.V9Config(
            recipe="v9-play-value",
            iters=2,
            seed=42,
            warm_start_dir=str(ROOT / "models"),
            out_dir=str(tmp / "val"),
            bf16=False,
            compile_models=False,
            eval_every=1,
            ckpt_every=2,
            value_batch_games=8,
            value_minibatch_size=128,
            value_u01_draws=4,
            value_val_games=8,
        )
        res_val = v9_train.run_v9(cfg_val, device_str="cpu")
        assert res_val["last_iter"] == 2
        rows = [json.loads(line) for line in (tmp / "val/metrics.jsonl").read_text().splitlines()]
        assert rows[-1]["policy_max_diff"] == 0.0, rows[-1]
        ihbn_mod.read_ihbn((tmp / "val/play_latest.ihbn").read_bytes())

        # 2. v9-pass smoke
        cfg_pass = v9_train.V9Config(
            recipe="v9-pass",
            iters=2,
            seed=43,
            warm_start_dir=str(ROOT / "models"),
            out_dir=str(tmp / "pass"),
            bf16=False,
            compile_models=False,
            eval_every=2,
            ckpt_every=2,
            pass_deals=2,
            pass_candidates=8,
            pass_worlds=6,
            pass_val_deals=4,
        )
        res_pass = v9_train.run_v9(cfg_pass, device_str="cpu")
        assert res_pass["last_iter"] == 2
        ihbn_mod.read_ihbn((tmp / "pass/pass_latest.ihbn").read_bytes())

        # 3. v9-belief smoke
        cfg_bel = v9_train.V9Config(
            recipe="v9-belief",
            iters=2,
            seed=44,
            warm_start_dir=str(ROOT / "models"),
            out_dir=str(tmp / "bel"),
            bf16=False,
            compile_models=False,
            eval_every=2,
            ckpt_every=2,
            belief_batch_games=8,
            belief_minibatch_size=64,
            belief_exact_rows=4,
            belief_val_rows=8,
        )
        res_bel = v9_train.run_v9(cfg_bel, device_str="cpu")
        assert res_bel["last_iter"] == 2
        ihbn_mod.read_ihbn((tmp / "bel/belief_latest.ihbn").read_bytes())


def test_gm_wta_exit_split_and_encoders():
    import numpy as np
    import obs as obs_mod
    import train_gm_wta_exit as exit_mod

    fams = np.repeat(np.arange(100, dtype=np.int64), 4)
    tr, va = exit_mod.split_by_family(fams, val_frac=0.10, seed=42)
    assert len(tr) > 0 and len(va) > 0
    assert len(set(fams[tr].tolist()) & set(fams[va].tolist())) == 0

    # Synthetic 128-byte pre-pass record -> check pass encoder matches obs.sparse_indices_pass
    cards = np.zeros((2, 52, 7), dtype=np.uint8)
    cards[0, :13, 0] = 1
    cards[1, 13:26, 0] = 1
    g = np.zeros((2, 54), dtype=np.uint8)
    g[:, 50] = 3
    h52, g54, hc13 = exit_mod.encode_pass_batch_np(cards, g, rules_id=3)
    assert h52.shape == (2, 52) and g54.shape == (2, 54) and hc13.shape == (2, 13)
    assert (hc13[0] == np.arange(13)).all()
    assert (hc13[1] == np.arange(13, 26)).all()
    assert int(g54[0, 50]) == 52 + obs_mod.GLOBAL_OFFSETS[50]

    # Play/belief encoder rules_id=3 token maps to offset 0
    d208, s106 = exit_mod.encode_play_or_belief_batch_np(cards, g, rules_id=3)
    assert d208.shape == (2, 208) and s106.shape == (2, 106)
    assert int(s106[0, 52 + 50]) == obs_mod.GLOBAL_BASE + obs_mod.GLOBAL_OFFSETS[50]


def test_value_rollout_partial_pass_masking():
    import math
    import obs as obs_mod

    torch.manual_seed(123)
    dev = torch.device("cpu")
    util = GPUUtilityTable().to(dev)
    v6_play = frozen_ihbn((ROOT / "models/play.ihbn").read_bytes(), dev)
    v5_pass = frozen_ihbn((ROOT / "models/pass.ihbn").read_bytes(), dev)

    pdir_base = obs_mod.GLOBAL_BASE + obs_mod.GLOBAL_OFFSETS[43]
    out_k_base = obs_mod.GLOBAL_BASE + obs_mod.GLOBAL_OFFSETS[48]
    in_k_base = obs_mod.GLOBAL_BASE + obs_mod.GLOBAL_OFFSETS[49]
    empty_plies = (28, 32, 36, 40)

    for frac in (0.5, 0.25, 1.0, 0.0):
        torch.manual_seed(1000 + int(frac * 100))
        B = 32
        ro = v9_train._collect_value_rollout(
            v6_play, v5_pass, util, B=B, target_score=75, rules_id=3,
            partial_pass_frac=frac, device=dev,
        )
        sparse = ro["sparse"].long()  # [52, B, 106]
        dense = ro["dense"]           # [52, B, 208]
        pdir = sparse[0, :, 52 + 43] - pdir_base
        is_hold = pdir == 3
        is_non_hold = ~is_hold
        n_nh = int(is_non_hold.sum().item())
        assert is_hold.any() and n_nh >= 4, f"Expected both Hold and non-Hold hands, got pdir={pdir}"

        out_known = sparse[:, :, 52 + 48] - out_k_base
        in_known = sparse[:, :, 52 + 49] - in_k_base
        out_cards_sum = dense[:, :, 52:104].sum(dim=2)
        in_cards_sum = dense[:, :, 104:156].sum(dim=2)

        # Hold hands MUST stay out_known=1, in_known=1 on all 52 plies (matching Rust rollout_observation)
        assert (out_known[:, is_hold] == 1).all()
        assert (in_known[:, is_hold] == 1).all()
        assert (out_cards_sum[:, is_hold] == 0).all()
        assert (in_cards_sum[:, is_hold] == 0).all()

        # Non-Hold hands: masked rows drop both dense pass planes and *_known globals cleanly
        nh_ok = out_known[:, is_non_hold]
        nh_ik = in_known[:, is_non_hold]
        assert torch.equal(nh_ok, nh_ik)
        assert (out_cards_sum[:, is_non_hold][nh_ok == 0] == 0).all()
        assert (in_cards_sum[:, is_non_hold][nh_ik == 0] == 0).all()
        assert (out_cards_sum[:, is_non_hold][nh_ok == 1] == 3).all()
        assert (in_cards_sum[:, is_non_hold][nh_ik == 1] == 3).all()

        # Verify EVERY empty-table lead ply (28, 32, 36, 40) gets exact partial_pass_frac masking
        lo = math.floor(n_nh * frac)
        hi = math.ceil(n_nh * frac)
        for ply in empty_plies:
            masked_cnt = int((nh_ok[ply] == 0).sum().item())
            assert lo <= masked_cnt <= hi, (
                f"frac={frac}, ply={ply}: masked_cnt={masked_cnt}, expected in [{lo}, {hi}] (n_nh={n_nh})"
            )


if __name__ == "__main__":
    test_stratified_pass_worlds_balances_qs()
    print("PASS test_stratified_pass_worlds_balances_qs")
    test_expected_u01_empty_table_matches_mc_and_has_grads()
    print("PASS test_expected_u01_empty_table_matches_mc_and_has_grads")
    test_v9_recipes_cpu_smoke()
    print("PASS test_v9_recipes_cpu_smoke")
    test_gm_wta_exit_split_and_encoders()
    print("PASS test_gm_wta_exit_split_and_encoders")
    test_value_rollout_partial_pass_masking()
    print("PASS test_value_rollout_partial_pass_masking")
