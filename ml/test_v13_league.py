#!/usr/bin/env python3
"""Unit & end-to-end tests for IronHeart v13 GPU Human-Clone League, R-NaD, Aux Heads & GM Refresh."""
from __future__ import annotations

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

ML_DIR = Path(__file__).resolve().parent
REPO_ROOT = ML_DIR.parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

import ihbn as ihbn_mod
from gpu_env import (
    _EnvTables,
    apply_passes_gpu,
    deal_hands_gpu,
    encode_play_obs_gpu,
    heuristic_pass_gpu,
    heuristic_play_gpu,
    legal_mask_gpu,
    step_gpu,
    swap_cd_state_gpu,
)
from gpu_models import frozen_ihbn
from human_meta import (
    EmpiricalHumanPassModel,
    HumanMetaBundle,
    refresh_gm_human_clones,
    swap_cd_play_obs,
)
from playok_wild_eval import INT_TO_PASS_DIR, card_str
from v13_league_zoo import (
    AuxHandValueHeads,
    GPUHumanCloneZoo,
    PFSPPoolTracker,
    V13LeagueConfig,
    build_seat_layout,
    compute_multistep_rnad_targets,
    compute_v13_aux_value_losses,
    rebalance_cohort_fractions,
    trick_stratified_normalize_adv,
)


def _make_dummy_empirical_pass(device: torch.device) -> EmpiricalHumanPassModel:
    return EmpiricalHumanPassModel(
        card_logits=torch.zeros((3, 52), device=device, dtype=torch.float32),
        void_bonus=torch.tensor([1.0, 0.9, 0.3, 0.3], device=device, dtype=torch.float32),
        short2_bonus=torch.tensor([0.3, 0.2, 0.0, 0.0], device=device, dtype=torch.float32),
        noise_scale=1.0,
        suit_corr_scale=1.2,
    ).to(device)


def _make_synthetic_spectator_jsonl(path: Path, n_hands: int = 15, seed: int = 123) -> list[str]:
    """Generate `n_hands` 100%-legal PlayOK spectator hands with varied Elo ratings (1450..1950)."""
    dev = torch.device("cpu")
    gen = torch.Generator(device=dev).manual_seed(seed)
    pre_hands, pdir, mscores = deal_hands_gpu(n_hands, dev, rules_id=3, target_score=75, generator=gen)
    passes = heuristic_pass_gpu(pre_hands, pdir)
    state = apply_passes_gpu(pre_hands, pdir, passes, mscores, rules_id=3, target_score=75, qs_breaks_hearts=True)

    tricks_by_hand: list[list[dict]] = [[] for _ in range(n_hands)]
    cur_cards: list[list[str]] = [[""] * 4 for _ in range(n_hands)]
    cur_leaders = [0] * n_hands
    play_cards_all: list[list[int]] = [[] for _ in range(n_hands)]

    for ply in range(52):
        legal = legal_mask_gpu(state)
        act = heuristic_play_gpu(state, legal, human_meta=False)
        pos = ply % 4
        if pos == 0:
            for b in range(n_hands):
                cur_leaders[b] = int(state.current_leader[b].item())
        for b in range(n_hands):
            c = int(act[b].item())
            cur_cards[b][pos] = card_str(c)
            play_cards_all[b].append(c)
        if pos == 3:
            for b in range(n_hands):
                tricks_by_hand[b].append({"leader": cur_leaders[b], "cards": list(cur_cards[b])})
        step_gpu(state, act)

    uids: list[str] = []
    with open(path, "w", encoding="utf-8") as fh:
        for b in range(n_hands):
            uid = hashlib.sha1(bytes(play_cards_all[b])).hexdigest()[:16]
            uids.append(uid)
            base_elo = 1800 + (b % 4) * 50 if b < (n_hands * 2) // 3 else 1450 + (b % 3) * 30
            rec = {
                "schema": "playok_spectated_v1",
                "source": "playok_spectator",
                "hand_uid": uid,
                "is_rated": True,
                "room_name": "test_room",
                "time_control_min": 5,
                "target_score": 75,
                "pass_dir": INT_TO_PASS_DIR[int(pdir[b].item())],
                "start_match_scores": [int(x) for x in mscores[b].tolist()],
                "players": [
                    {
                        "seat": s,
                        "username": f"player_{b}_{s}",
                        "rating": base_elo + s * 15,
                        "is_guest": False,
                    }
                    for s in range(4)
                ],
                "completed_tricks": tricks_by_hand[b],
            }
            fh.write(json.dumps(rec) + "\n")
    return uids


class TestV13League(unittest.TestCase):
    def test_rebalance_cohort_fractions_and_seat_layout(self) -> None:
        # Legacy default (human_zoo_frac=0.0) stays identical
        f0 = rebalance_cohort_fractions(0.25, 0.15, 0.45, 0.15, human_zoo_frac=0.0)
        self.assertAlmostEqual(sum(f0), 1.0, places=6)
        self.assertEqual(f0, (0.25, 0.15, 0.45, 0.15))

        # v13 human_zoo_frac=0.30 rebalances cleanly to sum == 1.0
        f1 = rebalance_cohort_fractions(0.25, 0.15, 0.45, 0.15, human_zoo_frac=0.30)
        self.assertAlmostEqual(sum(f1), 1.0, places=6)
        self.assertAlmostEqual(f1[2], 0.30, places=6)
        self.assertTrue(all(x >= 0.0 for x in f1))

        layout = build_seat_layout(
            B=256,
            frac_self=f1[0],
            frac_league=f1[1],
            frac_human=f1[2],
            frac_heur=f1[3],
            device=torch.device("cpu"),
            mixed_2v2_frac=0.35,
        )
        self.assertEqual(layout.learner_seat_mask.shape, (256, 4))
        self.assertEqual(layout.n_self + layout.n_league + layout.n_human + layout.n_heur, 256)
        self.assertEqual(layout.n_human_1v3 + layout.n_human_2v2, layout.n_human)
        self.assertGreater(layout.n_human_1v3, 0)
        self.assertGreater(layout.n_human_2v2, 0)

        self.assertTrue((layout.learner_seat_mask[layout.self_sl].sum(dim=1) == 4).all())
        self.assertTrue((layout.learner_seat_mask[layout.league_sl].sum(dim=1) == 1).all())
        self.assertTrue((layout.learner_seat_mask[layout.heur_sl].sum(dim=1) == 1).all())

        # Human cohort has 1v3 (sum==1) followed by 2v2 alternating opposite [T,F,T,F] and adjacent [T,T,F,F]
        h_mask = layout.learner_seat_mask[layout.human_sl]
        self.assertTrue((h_mask[: layout.n_human_1v3].sum(dim=1) == 1).all())
        m2v2 = h_mask[layout.n_human_1v3 :]
        self.assertTrue((m2v2.sum(dim=1) == 2).all())
        self.assertTrue(bool((m2v2[:, 2]).any().item()))  # opposite pairs present
        self.assertTrue(bool((m2v2[:, 1]).any().item()))  # adjacent pairs present
        self.assertAlmostEqual(
            layout.expected_learner_frac,
            float(layout.learner_seat_mask.float().mean().item()),
            places=6,
        )

    def test_gpu_human_clone_zoo_sampling(self) -> None:
        play_ihbn = REPO_ROOT / "models" / "play.ihbn"
        pass_ihbn = REPO_ROOT / "models" / "pass.ihbn"
        self.assertTrue(play_ihbn.is_file(), f"Missing {play_ihbn}")
        dev = torch.device("cpu")
        B = 32
        from v13_league_zoo import load_frozen_pass_ihbn

        play_m = frozen_ihbn(play_ihbn.read_bytes(), dev)
        pass_m = load_frozen_pass_ihbn(pass_ihbn.read_bytes(), dev) if pass_ihbn.is_file() else None
        zoo = GPUHumanCloneZoo(
            n_human=B,
            rules_id=3,
            device=dev,
            cfg=V13LeagueConfig(
                human_zoo_frac=0.30,
                neural_pass_mix_frac=0.30,
                aggression_frac=0.50,
                aggression_scale=0.45,
                human_heur_frac=0.20,
            ),
            human_play_models=[play_m, play_m],  # 2 clones to exercise static slice partitioning
            human_pass_empirical=_make_dummy_empirical_pass(dev),
            human_pass_neural=pass_m,
            compile_models=False,
        )
        self.assertEqual(zoo.num_play_clones, 2)

        gen = torch.Generator(device=dev).manual_seed(42)
        pre_hands, pdir, mscores = deal_hands_gpu(B, dev, rules_id=3, target_score=75, generator=gen)
        zoo.sample_hand_profiles(generator=gen)

        passes = zoo.sample_passes(pre_hands, pdir, mscores, target_score=75, generator=gen)
        self.assertEqual(tuple(passes.shape), (B, 4, 3))
        for b in range(B):
            for s in range(4):
                cards = passes[b, s].tolist()
                self.assertEqual(len(set(cards)), 3)
                for c in cards:
                    self.assertTrue(bool(pre_hands[b, s, c].item()))

        st = apply_passes_gpu(pre_hands, pdir, passes, mscores, rules_id=3, target_score=75, qs_breaks_hearts=True)
        for ply in range(8):
            legal = legal_mask_gpu(st)
            d208, s106, tac24, _ = encode_play_obs_gpu(st, seat=None, legal_mask=legal)
            fallback = torch.zeros((B, 52), device=dev)
            act = zoo.select_actions(
                step=ply,
                human_view=st,
                dense_208_h=d208,
                sparse_106_h=s106,
                tactical_24_h=tac24,
                legal_h=legal,
                actor_h=st.current_actor,
                fallback_pol_h=fallback,
                amp_dtype=None,
                sparse_dtype=torch.long,
                generator=gen,
            )
            self.assertEqual(tuple(act.shape), (B,))
            self.assertTrue(bool(legal[st.b_idx, act].all().item()), "Zoo produced illegal action!")
            step_gpu(st, act)

    def test_pfsp_pool_tracker(self) -> None:
        pfsp = PFSPPoolTracker(max_size=4, beta=2.0, ema_decay=0.5)
        for _ in range(3):
            pfsp.on_push()
        for _ in range(10):
            pfsp.update(0, 0.50)  # easy snapshot
            pfsp.update(1, 0.05)  # hard snapshot
            pfsp.update(2, 0.25)  # neutral snapshot

        rng = np.random.default_rng(123)
        counts = [0, 0, 0]
        for _ in range(600):
            counts[pfsp.sample_index(3, rng)] += 1
        self.assertGreater(counts[1], counts[2])
        self.assertGreater(counts[2], counts[0])

        # State dict roundtrip & ring-buffer eviction
        sd = pfsp.state_dict()
        pfsp2 = PFSPPoolTracker(max_size=4, beta=2.0)
        pfsp2.load_state_dict(sd)
        self.assertEqual(len(pfsp2._ema_u), 3)
        pfsp2.on_push()
        pfsp2.on_push()
        self.assertEqual(len(pfsp2._ema_u), 4)

    def test_multistep_rnad_and_td_lambda_targets(self) -> None:
        B, P = 8, 48
        torch.manual_seed(0)
        buf_actor = torch.arange(P).remainder(4).unsqueeze(1).expand(P, B).clone()
        buf_v_all4 = torch.rand(P, B, 4) * 0.5 + 0.1
        buf_v_base = buf_v_all4[:, :, 0].clone()
        is_self = torch.tensor([True] * 4 + [False] * 4)
        buf_is_lrn = torch.where(is_self.unsqueeze(0), torch.ones((P, B), dtype=torch.bool), buf_actor == 0)

        u_raw = torch.rand(B, 4) + 0.1
        u_end = u_raw / u_raw.sum(dim=1, keepdim=True)

        # Game 0: seat 2 shoots the moon (13 hearts + Q♠); Game 4: seat 0 shoots the moon
        final_hearts = torch.tensor(
            [
                [0, 0, 13, 0],
                [5, 3, 3, 2],
                [4, 4, 3, 2],
                [6, 3, 2, 2],
                [13, 0, 0, 0],
                [5, 4, 2, 2],
                [3, 5, 3, 2],
                [0, 0, 0, 13],
            ],
            dtype=torch.long,
        )
        final_queen = torch.tensor([2, 0, 1, 2, 0, 3, 1, 3], dtype=torch.long)
        final_hp = torch.tensor(
            [
                [26, 26, 0, 26],   # moon adjusted: shooter seat 2 gets 0, others 26
                [18, 3, 3, 2],
                [4, 17, 3, 2],
                [6, 3, 15, 2],
                [0, 26, 26, 26],   # seat 0 shot moon
                [5, 4, 2, 15],
                [3, 18, 3, 2],
                [26, 26, 26, 0],   # seat 3 shot moon
            ],
            dtype=torch.long,
        )
        logp_old = torch.full((P, B), -1.0)
        logp_mag = torch.full((P, B), -2.0)  # logp_old - logp_mag = +1.0 => negative R-NaD penalty

        res_mc = compute_multistep_rnad_targets(
            u_end=u_end,
            final_hearts_abs=final_hearts,
            final_queen_abs=final_queen,
            final_hand_pts_abs=final_hp,
            buf_actor=buf_actor,
            buf_v_base=buf_v_base,
            buf_v_all4=buf_v_all4,
            buf_logp_old=logp_old,
            buf_logp_mag=logp_mag,
            buf_is_learner=buf_is_lrn,
            is_self_game=is_self,
            value_target_mode="mc",
            rnad_eta=0.0,
        )
        # MC value target equals terminal u_end rotated to actor frame
        self.assertTrue(torch.allclose(res_mc["target_u01_v13"], res_mc["target_u01_mc"], atol=1e-6))
        # At ply=0, actor=0, so relative seat == absolute seat!
        self.assertEqual(res_mc["moon_cls"][0].tolist(), [3, 0, 0, 0, 1, 0, 0, 4])
        # Game 0 raw points at ply=0: seat 2 took 26/26 = 1.0, effective moon-adjusted = 0.0
        self.assertAlmostEqual(float(res_mc["raw_pts_rel"][0, 0, 2].item()), 1.0, places=6)
        self.assertAlmostEqual(float(res_mc["eff_pts_rel"][0, 0, 2].item()), 0.0, places=6)
        self.assertAlmostEqual(float(res_mc["eff_pts_rel"][0, 0, 0].item()), 1.0, places=6)

        res_v13 = compute_multistep_rnad_targets(
            u_end=u_end,
            final_hearts_abs=final_hearts,
            final_queen_abs=final_queen,
            final_hand_pts_abs=final_hp,
            buf_actor=buf_actor,
            buf_v_base=buf_v_base,
            buf_v_all4=buf_v_all4,
            buf_logp_old=logp_old,
            buf_logp_mag=logp_mag,
            buf_is_learner=buf_is_lrn,
            is_self_game=is_self,
            value_target_mode="td_lambda_mc",
            mc_blend=0.50,
            rnad_eta=0.05,
        )
        self.assertTrue(torch.isfinite(res_v13["adv"]).all())
        self.assertTrue(torch.isfinite(res_v13["target_u01_v13"]).all())
        self.assertGreaterEqual(float(res_v13["target_u01_v13"].min().item()), 0.0)
        self.assertLessEqual(float(res_v13["target_u01_v13"].max().item()), 1.0)
        # Non-selfplay learner moves strictly receive negative multi-step R-NaD reward shift
        m_ns_lrn = (~is_self).unsqueeze(0) & buf_is_lrn
        diff_ns = (res_v13["adv"] - res_mc["adv"])[m_ns_lrn]
        self.assertTrue(bool((diff_ns < 0.0).all().item()))

    def test_trick_stratified_normalize_adv(self) -> None:
        torch.manual_seed(11)
        trick_idx = torch.cat([
            torch.zeros(100, dtype=torch.long),
            torch.full((100,), 5, dtype=torch.long),
            torch.full((100,), 10, dtype=torch.long),
        ])
        is_lrn = torch.ones(300, dtype=torch.bool)
        adv = torch.cat([
            torch.randn(100) * 0.1 + 5.0,
            torch.randn(100) * 3.0 - 2.0,
            torch.randn(100) * 0.5 + 1.0,
        ])
        normed = trick_stratified_normalize_adv(adv, is_lrn, trick_idx, clip=6.0)
        self.assertTrue(torch.isfinite(normed).all())
        for sl in (slice(0, 100), slice(100, 200), slice(200, 300)):
            self.assertAlmostEqual(float(normed[sl].mean().item()), 0.0, places=2)
            self.assertAlmostEqual(float(normed[sl].std(unbiased=False).item()), 1.0, places=1)

        # Empty middle bucket falls back cleanly without NaN
        adv2 = torch.randn(40)
        ti2 = torch.cat([torch.zeros(20, dtype=torch.long), torch.full((20,), 9, dtype=torch.long)])
        n2 = trick_stratified_normalize_adv(adv2, torch.ones(40, dtype=torch.bool), ti2)
        self.assertTrue(torch.isfinite(n2).all())

    def test_aux_hand_value_heads_grad_flow(self) -> None:
        B = 16
        aux = AuxHandValueHeads(hidden_dim=64)
        v_logits = torch.randn(B, 149, requires_grad=True)
        u_res = torch.randn(B, 4, requires_grad=True)
        score_ctx = torch.randn(B, 16)

        raw_p, eff_p, moon_l = aux(v_logits, u_res, score_ctx)
        self.assertEqual(tuple(raw_p.shape), (B, 4))
        self.assertEqual(tuple(eff_p.shape), (B, 4))
        self.assertEqual(tuple(moon_l.shape), (B, 5))

        t_raw = torch.rand(B, 4)
        t_raw = t_raw / t_raw.sum(dim=1, keepdim=True)
        t_eff = torch.rand(B, 4)
        t_moon = torch.randint(0, 5, (B,))
        w = torch.ones(B)
        loss_pts, loss_moon = compute_v13_aux_value_losses(
            aux, v_logits, u_res, score_ctx, t_raw, t_eff, t_moon, w
        )
        total = loss_pts + loss_moon
        self.assertTrue(torch.isfinite(total).all())
        total.backward()
        self.assertIsNotNone(v_logits.grad)
        self.assertIsNotNone(u_res.grad)
        self.assertGreater(float(v_logits.grad.abs().sum().item()), 0.0)
        self.assertGreater(float(u_res.grad.abs().sum().item()), 0.0)

    def test_swap_cd_play_obs_exact_parity_vs_state(self) -> None:
        dev = torch.device("cpu")
        B = 16
        gen = torch.Generator(device=dev).manual_seed(99)
        pre_hands, pdir, mscores = deal_hands_gpu(B, dev, rules_id=3, target_score=75, generator=gen)
        passes = heuristic_pass_gpu(pre_hands, pdir)
        st = apply_passes_gpu(pre_hands, pdir, passes, mscores, rules_id=3, target_score=75, qs_breaks_hearts=True)

        # 1. Trick 0 (ply=1): enforce_post_trick0=True MUST leave everything 100% unchanged!
        act0 = legal_mask_gpu(st).float().argmax(dim=1)
        step_gpu(st, act0)
        leg_t0 = legal_mask_gpu(st)
        d0, s0, tac0, _ = encode_play_obs_gpu(st, seat=None, legal_mask=leg_t0)
        a0 = heuristic_play_gpu(st, leg_t0, human_meta=False)
        d0_o, s0_o, tac0_o, leg0_o, a0_o = swap_cd_play_obs(
            d0, s0, tac0, leg_t0, a0,
            flip_mask=torch.ones(B, dtype=torch.bool),
            enforce_post_trick0=True,
        )
        self.assertEqual(float((d0_o - d0).abs().max().item()), 0.0)
        self.assertEqual(int((s0_o - s0).abs().max().item()), 0)
        self.assertEqual(float((tac0_o - tac0).abs().max().item()), 0.0)
        self.assertTrue(torch.equal(leg0_o, leg_t0))
        self.assertTrue(torch.equal(a0_o, a0))

        # 2. Advance to trick 5 (ply=20) and verify BIT-EXACT 0.0 parity vs swap_cd_state_gpu!
        for _ in range(19):
            leg = legal_mask_gpu(st)
            act = heuristic_play_gpu(st, leg, human_meta=False)
            step_gpu(st, act)
        self.assertEqual(st.trick_idx, 5)

        leg_orig = legal_mask_gpu(st)
        d_orig, s_orig, tac_orig, _ = encode_play_obs_gpu(st, seat=None, legal_mask=leg_orig)
        act_orig = heuristic_play_gpu(st, leg_orig, human_meta=False)

        st_sw = swap_cd_state_gpu(st)
        leg_ref = legal_mask_gpu(st_sw)
        d_ref, s_ref, tac_ref, _ = encode_play_obs_gpu(st_sw, seat=None, legal_mask=leg_ref)
        tb = _EnvTables.get(dev)
        act_ref = tb.cd_card_perm[act_orig]

        d_sw, s_sw, tac_sw, leg_sw, act_sw = swap_cd_play_obs(
            d_orig, s_orig, tac_orig, leg_orig, act_orig,
            flip_mask=torch.ones(B, dtype=torch.bool),
            enforce_post_trick0=True,
            trick_idx=torch.full((B,), st.trick_idx, dtype=torch.long),
        )
        self.assertEqual(float((d_sw - d_ref).abs().max().item()), 0.0)
        self.assertEqual(int((s_sw - s_ref).abs().max().item()), 0)
        self.assertEqual(float((tac_sw - tac_ref).abs().max().item()), 0.0)
        self.assertTrue(torch.equal(leg_sw, leg_ref))
        self.assertTrue(torch.equal(act_sw, act_ref))

    def test_gm_clone_refresh_min_elo_and_zero_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            spec_jsonl = td_p / "spectated.jsonl"
            uids = _make_synthetic_spectator_jsonl(spec_jsonl, n_hands=15, seed=77)
            locked_uids = uids[:3]
            val_manifest = td_p / "locked_val.json"
            val_manifest.write_text(json.dumps({"locked_val_uids": locked_uids}), encoding="utf-8")

            out_dir = td_p / "gm_out"
            res = refresh_gm_human_clones(
                input_paths=[spec_jsonl],
                val_manifest_path=val_manifest,
                init_play_path=REPO_ROOT / "models" / "play.ihbn",
                out_dir=out_dir,
                min_elo=1700,
                min_elo_fallback_rows=1,
                cd_symmetry_aug=True,
                steps=4,
                batch_size=16,
                eval_every=4,
                ema_decay=0.95,
                calibrate_temp=False,
                qat=False,
                device_str="cpu",
                seed=42,
            )
            self.assertEqual(res["zero_leakage_overlap"], 0)
            ps = res["play_summary"]
            self.assertEqual(ps["min_elo_applied"], 1700)
            self.assertTrue(ps["cd_symmetry_aug"])
            self.assertLess(ps["n_train_rows_after_elo"], ps["n_train_rows_before_elo"])
            self.assertGreater(ps["n_train_rows_after_elo"], 0)

            ihbn_path = Path(res["artifacts"]["human_play_ihbn"])
            bundle_path = Path(res["artifacts"]["human_bundle_pt"])
            self.assertTrue(ihbn_path.is_file())
            self.assertTrue(bundle_path.is_file())
            hdr = ihbn_mod.read_ihbn(ihbn_path.read_bytes())
            self.assertIn("arch_id", hdr)
            _ = frozen_ihbn(ihbn_path.read_bytes(), torch.device("cpu"))
            bnd = HumanMetaBundle.load(bundle_path, device="cpu")
            self.assertIn("trick_idx", bnd.play)
            self.assertIn("opp_rating", bnd.play)

    def test_modal_v13_ddp_cmd_and_blackwell_routing(self) -> None:
        try:
            import modal_v12_train as m12
        except ImportError:
            self.skipTest("modal not installed in local .venv")
        target = m12._resolve_modal_target("B200:8")
        self.assertEqual(target[0], "run_v12_ddp_b200_8")
        self.assertTrue(target[3])

        cmd = m12._build_ddp_torchrun_cmd(
            nproc=8, arch="v4c", d_model=384, n_heads=6, total_steps=1000,
            batch_games=4096, minibatch_size=8192, steps_per_rollout=24,
            lr=4e-4, lr_min=3e-5, warmup_steps=50, auto_scale_lr=True,
            weight_decay=3e-2, frac_self=0.25, frac_league=0.15, frac_human=0.45, frac_heur=0.15,
            v13_league=True, dropout=0.08, belief_logit_l2=1e-4, real_playok_frac=0.01,
            w_ppo=0.5, moon_threat_weight=2.0, w_rnad_kl=0.1, w_distill_start=0.5,
            w_distill_end=0.05, exact_dp_every=64, exact_dp_rows=32, eval_every=200,
            ckpt_every=200, log_every=25, compile_train=True, compile_env=True,
            fp8_linear=True, fp8_recipe="rowwise", async_rollout=True, cd_symmetry_aug=True,
            profile_steady=True, resume="auto", max_wall_minutes=120.0, out_dir="/vol/runs/test",
            seed=42, resolved_jsonl="", resolved_human_train="", resolved_locked_val="",
            resolved_self_pass="", resolved_human_play="", resolved_bundle="",
        )
        for flag in (
            "--human-zoo-frac",
            "--pfsp-beta",
            "--multistep-rnad-eta",
            "--value-target-mode",
            "--trick-stratified-adv",
            "--w-aux-hand-pts",
            "--w-aux-moon-brier",
            "--fp8-linear",
            "--async-rollout",
        ):
            self.assertIn(flag, cmd, f"Missing {flag} in DDP torchrun cmd")

    def test_v12_online_training_cpu_e2e_v13_league(self) -> None:
        from v12_online_train import V12Config, run_v12_online_training

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "v13_cpu_smoke"
            cfg = V12Config(
                arch="v4c",
                arch_kwargs={
                    "d_model": 64,
                    "n_heads": 1,
                    "d_ff": 128,
                    "n_stem_blocks": 1,
                    "n_axial_layers": 1,
                    "n_hist_layers": 1,
                    "n_card_layers": 1,
                },
                bf16=False,
                compile_train=False,
                compile_env=False,
                async_rollout=False,
                total_steps=4,
                batch_games=16,
                minibatch_size=32,
                steps_per_rollout=2,
                human_zoo_frac=0.30,
                human_zoo_mixed_frac=0.35,
                pfsp_beta=1.5,
                multistep_rnad_eta=0.05,
                value_target_mode="td_lambda_mc",
                value_mc_blend=0.50,
                trick_stratified_adv=True,
                w_aux_hand_pts=0.50,
                w_aux_moon_brier=0.35,
                aux_hidden_dim=32,
                league_snapshot_every=2,
                exact_dp_every=100,
                eval_every=4,
                self_val_games=8,
                ckpt_every=2,
                log_every=2,
                profile_steady=False,
                resume="never",
                models_dir=str(REPO_ROOT / "models"),
                core_dir=str(REPO_ROOT / "src" / "core"),
                out_dir=str(out_dir),
                seed=42,
            )
            summ = run_v12_online_training(cfg)
            self.assertEqual(summ["steps_completed"], 4)
            self.assertEqual(summ["throughput"]["nan_steps"], 0)
            self.assertIn("v13_league", summ)
            self.assertTrue(summ["v13_league"]["human_zoo_active"])
            self.assertGreater(summ["v13_league"]["human_2v2_games"], 0)
            self.assertEqual(summ["v13_league"]["value_target_mode"], "td_lambda_mc")
            self.assertTrue((out_dir / "latest_v12.pt").is_file())
            ckpt = torch.load(out_dir / "latest_v12.pt", map_location="cpu", weights_only=False)
            self.assertIn("aux_heads", ckpt)
            self.assertIsNotNone(ckpt["aux_heads"])

            # Verify clean resume from step 4 -> step 6 with aux_heads restored!
            cfg2 = V12Config(**{**cfg.__dict__, "total_steps": 6, "eval_every": 6, "resume": "auto"})
            summ2 = run_v12_online_training(cfg2)
            self.assertEqual(summ2["steps_completed"], 6)
            self.assertEqual(summ2["throughput"]["nan_steps"], 0)

    def test_p0_2_unweighted_proper_live_moon_head_and_class_allowed(self) -> None:
        from gpu_models import ValueLossGPU, value_head_expected_u01_gpu
        from gpu_utility import GPUUtilityTable

        dev = torch.device("cpu")
        vl = ValueLossGPU().to(dev)

        # Row 0: no hearts/QS taken yet -> all 5 classes allowed
        # Row 1: seat 0 took 3 hearts and QS -> only {no_moon, seat0} allowed
        # Row 2: seat 0 took 2 hearts, seat 1 took 1 heart -> only {no_moon} allowed
        h = torch.tensor([[0, 0, 0, 0], [3, 0, 0, 0], [2, 1, 0, 0]], dtype=torch.long, device=dev)
        table_hearts = torch.zeros(3, dtype=torch.long, device=dev)
        candidate_w = torch.ones((3, 4), dtype=torch.bool, device=dev)
        queen_completed = torch.tensor([-1, 0, -1], dtype=torch.long, device=dev)
        queen_bundled = torch.zeros(3, dtype=torch.bool, device=dev)
        allowed = vl.compute_class_allowed(h, table_hearts, candidate_w, queen_completed, queen_bundled)
        self.assertEqual(allowed[0].tolist(), [True, True, True, True, True])
        self.assertEqual(allowed[1].tolist(), [True, True, False, False, False])
        self.assertEqual(allowed[2].tolist(), [True, False, False, False, False])

        # Strictly proper unweighted live Brier check:
        # With true moon probability p=0.10 (class 1 vs class 0), an unweighted proper scoring rule
        # has minimum at q=0.10, whereas a 4x moon-upweighted loss would have minimum at q=4p/(3p+1)=0.3077!
        aux = AuxHandValueHeads(hidden_dim=32)
        N = 100
        t_moon = torch.zeros(N, dtype=torch.long)
        t_moon[:10] = 1  # exact 10% positive rate
        t_raw = torch.full((N, 4), 0.25)
        t_eff = torch.full((N, 4), 0.25)
        u_res = torch.zeros((N, 4))
        s_ctx = torch.zeros((N, 16))
        w = torch.ones(N)
        ca = torch.zeros((N, 5), dtype=torch.bool)
        ca[:, 0] = True
        ca[:, 1] = True

        def _live_moon_loss_at_prob(q: float) -> float:
            vl_in = torch.zeros((N, 149))
            vl_in[:, 0] = 0.0
            vl_in[:, 1] = float(np.log(q / (1.0 - q)))
            _, l_moon = compute_v13_aux_value_losses(
                aux, vl_in, u_res, s_ctx, t_raw, t_eff, t_moon, w,
                class_allowed=ca,
            )
            return float(l_moon.item())

        with torch.no_grad():
            for p in aux.parameters():
                p.zero_()
        loss_at_true_p = _live_moon_loss_at_prob(0.10)
        loss_at_biased_4x = _live_moon_loss_at_prob(0.3077)
        self.assertLess(loss_at_true_p, loss_at_biased_4x)

        # Vectorized value_head_expected_u01_gpu works for target_score up to 150 and sums to 1.0
        util_tbl = GPUUtilityTable(REPO_ROOT / "src" / "core").to(dev)
        v_logits = torch.randn(3, 149)
        scores_rel = torch.tensor([[10, 20, 30, 40], [60, 70, 80, 90], [110, 120, 130, 140]], dtype=torch.long)
        tgt_scores = torch.tensor([75, 100, 150], dtype=torch.long)
        u01 = value_head_expected_u01_gpu(
            v_logits, scores_rel, h, table_hearts, candidate_w, queen_completed, queen_bundled,
            util_tbl, target_score=tgt_scores, rules_id=3,
        )
        self.assertEqual(tuple(u01.shape), (3, 4))
        self.assertTrue(torch.isfinite(u01).all())
        self.assertTrue(((u01 >= 0.0) & (u01 <= 1.0)).all())
        self.assertTrue(torch.allclose(u01.sum(dim=1), torch.ones(3), atol=2.5e-3))

    def test_p0_3_unified_moon_eff_pts_and_moon_minus26_head(self) -> None:
        from gpu_utility import GPUUtilityTable

        dev = torch.device("cpu")
        util_tbl = GPUUtilityTable(REPO_ROOT / "src" / "core").to(dev)
        B, P = 4, 48
        buf_actor = torch.arange(P).remainder(4).unsqueeze(1).expand(P, B).clone()
        buf_v_all4 = torch.full((P, B, 4), 0.25)
        buf_v_base = torch.full((P, B), 0.25)
        buf_logp = torch.full((P, B), -1.0)
        buf_is_lrn = torch.ones((P, B), dtype=torch.bool)
        is_self = torch.ones(B, dtype=torch.bool)
        u_end = torch.full((B, 4), 0.25)

        # Game 0: seat 0 shoots moon with match_scores=[65, 20, 20, 20] @ target=75 -> -26 strictly beats +26!
        # Game 1: seat 0 shoots moon with match_scores=[10, 60, 60, 60] @ target=75 -> +26 busts all opps (wins)!
        # Game 2/3: no moon
        final_hearts = torch.tensor([[13, 0, 0, 0], [13, 0, 0, 0], [5, 3, 3, 2], [4, 4, 3, 2]], dtype=torch.long)
        final_queen = torch.tensor([0, 0, 1, 2], dtype=torch.long)
        final_hp = torch.tensor([[0, 26, 26, 26], [0, 26, 26, 26], [5, 16, 3, 2], [4, 4, 16, 2]], dtype=torch.long)
        mscores = torch.tensor([[65, 20, 20, 20], [10, 60, 60, 60], [20, 20, 20, 20], [30, 30, 30, 30]], dtype=torch.long)

        res = compute_multistep_rnad_targets(
            u_end=u_end,
            final_hearts_abs=final_hearts,
            final_queen_abs=final_queen,
            final_hand_pts_abs=final_hp,
            buf_actor=buf_actor,
            buf_v_base=buf_v_base,
            buf_v_all4=buf_v_all4,
            buf_logp_old=buf_logp,
            buf_logp_mag=buf_logp,
            buf_is_learner=buf_is_lrn,
            is_self_game=is_self,
            match_scores_abs=mscores,
            target_score=75,
            util_table=util_tbl,
        )
        # Unified moon-adjusted eff_pts_rel: shooter gets 0.0, others get 1.0 (26/26)
        self.assertAlmostEqual(float(res["eff_pts_rel"][0, 0, 0].item()), 0.0, places=6)
        self.assertAlmostEqual(float(res["eff_pts_rel"][0, 0, 1].item()), 1.0, places=6)
        # Moon choice target: game 0 prefers -26 (1.0), game 1 prefers +26 (0.0)
        self.assertAlmostEqual(float(res["moon_minus26"][0, 0].item()), 1.0, places=6)
        self.assertAlmostEqual(float(res["moon_minus26"][0, 1].item()), 0.0, places=6)

        # AuxHandValueHeads moon_minus26_head forward & gradient flow
        aux = AuxHandValueHeads(hidden_dim=32)
        v_logits = torch.randn(B, 149, requires_grad=True)
        u_res = torch.randn(B, 4, requires_grad=True)
        s_ctx = torch.randn(B, 16)
        raw_p, eff_p, moon_l, m26_l = aux(v_logits, u_res, s_ctx, return_minus26=True)
        self.assertEqual(tuple(m26_l.shape), (B,))
        lp, lm = compute_v13_aux_value_losses(
            aux, v_logits, u_res, s_ctx,
            res["raw_pts_rel"][0], res["eff_pts_rel"][0], res["moon_cls"][0],
            torch.ones(B),
            moon_minus26_target=res["moon_minus26"][0],
        )
        (lp + lm).backward()
        self.assertIsNotNone(aux.moon_minus26_head.weight.grad)
        self.assertGreater(float(aux.moon_minus26_head.weight.grad.abs().sum().item()), 0.0)

    def test_p0_4_td_lambda_no_self_bootstrap_leak(self) -> None:
        """Verify TD(lambda) target g_abs[t] NEVER depends on v_abs_all[t] (only t+1..P-1 and u_end)."""
        B, P = 4, 48
        torch.manual_seed(2025)
        buf_actor = torch.arange(P).remainder(4).unsqueeze(1).expand(P, B).clone()
        buf_v_all4 = torch.rand(P, B, 4) * 0.4 + 0.1
        buf_v_base = buf_v_all4[:, :, 0].clone()
        buf_logp = torch.full((P, B), -1.0)
        buf_is_lrn = torch.ones((P, B), dtype=torch.bool)
        is_self = torch.ones(B, dtype=torch.bool)
        u_raw = torch.rand(B, 4) + 0.1
        u_end = u_raw / u_raw.sum(dim=1, keepdim=True)
        fh = torch.tensor([[5, 3, 3, 2]] * B, dtype=torch.long)
        fq = torch.zeros(B, dtype=torch.long)
        fhp = torch.tensor([[18, 3, 3, 2]] * B, dtype=torch.long)

        res_a = compute_multistep_rnad_targets(
            u_end=u_end, final_hearts_abs=fh, final_queen_abs=fq, final_hand_pts_abs=fhp,
            buf_actor=buf_actor, buf_v_base=buf_v_base, buf_v_all4=buf_v_all4,
            buf_logp_old=buf_logp, buf_logp_mag=buf_logp, buf_is_learner=buf_is_lrn,
            is_self_game=is_self, value_target_mode="td_lambda", gae_lambda=0.80,
        )

        # Perturb ONLY ply t=5 massively in buf_v_all4!
        buf_v_all4_pert = buf_v_all4.clone()
        buf_v_all4_pert[5] = 0.99
        res_b = compute_multistep_rnad_targets(
            u_end=u_end, final_hearts_abs=fh, final_queen_abs=fq, final_hand_pts_abs=fhp,
            buf_actor=buf_actor, buf_v_base=buf_v_base, buf_v_all4=buf_v_all4_pert,
            buf_logp_old=buf_logp, buf_logp_mag=buf_logp, buf_is_learner=buf_is_lrn,
            is_self_game=is_self, value_target_mode="td_lambda", gae_lambda=0.80,
        )

        # Target at ply 5 MUST be strictly invariant to buf_v_all4[5] (zero self-bootstrap leak!)
        self.assertEqual(float((res_a["target_u01_v13"][5] - res_b["target_u01_v13"][5]).abs().max().item()), 0.0)
        # Target at ply 4 MUST bootstrap from ply 5 (strictly changes when buf_v_all4[5] changes!)
        self.assertGreater(float((res_a["target_u01_v13"][4] - res_b["target_u01_v13"][4]).abs().max().item()), 1e-3)
        # Last ply (P-1) MUST equal exact terminal MC u_end (zero self-bootstrap, within fp32 simplex rounding!)
        self.assertLess(float((res_a["target_u01_v13"][P - 1] - res_a["target_u01_mc"][P - 1]).abs().max().item()), 1e-6)

    def test_p1_mixed_targets_cohort_oracle_and_v13_cli_preset(self) -> None:
        from gpu_env import ORACLE_DIM, sample_mixed_target_scores_gpu
        from gpu_models import ORACLE_COHORT_DIM, OracleCriticGPU
        from v12_online_train import build_v12_config_from_args, parse_args

        dev = torch.device("cpu")
        gen = torch.Generator(device=dev).manual_seed(1234)
        tgts = sample_mixed_target_scores_gpu(2000, dev, generator=gen)
        uniq = set(tgts.tolist())
        self.assertEqual(uniq, {75, 100, 150})
        f75 = float((tgts == 75).float().mean().item())
        f100 = float((tgts == 100).float().mean().item())
        f150 = float((tgts == 150).float().mean().item())
        self.assertAlmostEqual(f75, 0.60, delta=0.05)
        self.assertAlmostEqual(f100, 0.34, delta=0.05)
        self.assertAlmostEqual(f150, 0.06, delta=0.03)

        # Tensor target_score up to 150 works cleanly through deal -> pass -> obs encode
        pre_h, pdir, mscores = deal_hands_gpu(12, dev, rules_id=3, target_score=tgts[:12], generator=gen)
        st = apply_passes_gpu(pre_h, pdir, None, mscores, rules_id=3, target_score=tgts[:12])
        d208, s106, tac24, _ = encode_play_obs_gpu(st)
        self.assertTrue(torch.isfinite(d208).all())
        self.assertTrue(torch.isfinite(tac24).all())

        # Cohort-conditioned OracleCriticGPU: 536-dim input & 0.25 output bias init
        self.assertEqual(ORACLE_DIM + ORACLE_COHORT_DIM, 536)
        oc = OracleCriticGPU(in_dim=ORACLE_DIM + ORACLE_COHORT_DIM, hidden=64, init_bias=0.25)
        self.assertTrue(torch.allclose(oc.head.bias, torch.full((4,), 0.25), atol=1e-6))
        out0 = oc(torch.zeros((4, 536)))
        self.assertEqual(tuple(out0.shape), (4, 4))
        self.assertAlmostEqual(float(out0.mean().item()), 0.25, delta=0.10)

        # CLI --v13-league preset resolution (eliminates double R-NaD & sets w_distill_end=0.0)
        cfg_v13 = build_v12_config_from_args(parse_args(["--v13-league"]))
        self.assertTrue(cfg_v13.v13_mode)
        self.assertTrue(cfg_v13.mixed_targets)
        self.assertTrue(cfg_v13.cohort_oracle)
        self.assertAlmostEqual(cfg_v13.pass_mask_frac, 0.15, places=6)
        self.assertAlmostEqual(cfg_v13.multistep_rnad_eta, 0.05, places=6)
        self.assertAlmostEqual(cfg_v13.w_rnad_kl, 0.0, places=6)
        self.assertAlmostEqual(cfg_v13.w_distill_end, 0.0, places=6)

        # Explicit overrides respected
        cfg_ovr = build_v12_config_from_args(
            parse_args(["--v13-league", "--w-rnad-kl", "0.04", "--w-distill-end", "0.02", "--pass-mask-frac", "0.0"])
        )
        self.assertAlmostEqual(cfg_ovr.w_rnad_kl, 0.04, places=6)
        self.assertAlmostEqual(cfg_ovr.w_distill_end, 0.02, places=6)
        self.assertAlmostEqual(cfg_ovr.pass_mask_frac, 0.0, places=6)

        # Legacy non-v13 defaults unchanged
        cfg_v12 = build_v12_config_from_args(parse_args([]))
        self.assertFalse(cfg_v12.v13_mode)
        self.assertAlmostEqual(cfg_v12.w_rnad_kl, 0.10, places=6)
        self.assertAlmostEqual(cfg_v12.w_distill_end, 0.05, places=6)

    def test_p1_elo_matched_val_and_3clone_elo_zoo_refresh(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            spec_jsonl = td_p / "spectated_zoo.jsonl"
            uids = _make_synthetic_spectator_jsonl(spec_jsonl, n_hands=18, seed=88)
            locked_uids = uids[:4]
            val_manifest = td_p / "locked_val.json"
            val_manifest.write_text(json.dumps({"locked_val_uids": locked_uids}), encoding="utf-8")

            res = refresh_gm_human_clones(
                input_paths=[spec_jsonl],
                val_manifest_path=val_manifest,
                init_play_path=REPO_ROOT / "models" / "play.ihbn",
                out_dir=td_p / "zoo_out",
                min_elo=1700,
                train_elo_zoo=True,
                min_elo_fallback_rows=1,
                val_min_elo_rows=1,
                cd_symmetry_aug=True,
                steps=2,
                batch_size=8,
                eval_every=2,
                ema_decay=0.95,
                calibrate_temp=False,
                qat=False,
                device_str="cpu",
                seed=42,
            )
            self.assertEqual(res["zero_leakage_overlap"], 0)
            ps = res["play_summary"]
            self.assertTrue(ps["val_elo_matched"])
            self.assertLess(ps["n_val_rows_after_elo"], ps["n_val_rows_before_elo"])
            self.assertEqual(len(res["elo_zoo_summaries"]), 3)
            self.assertEqual(
                set(res["elo_zoo_summaries"].keys()),
                {"elo1300_1550", "elo1600_1799", "elo1800p"},
            )
            zoo_paths = res["artifacts"]["elo_zoo_play_ihbns"]
            self.assertEqual(len(zoo_paths), 3)
            for zp in zoo_paths:
                self.assertTrue(Path(zp).is_file())
                _ = frozen_ihbn(Path(zp).read_bytes(), torch.device("cpu"))
            self.assertEqual(res["artifacts"]["human_play_paths"], ",".join(zoo_paths))

    def test_v12_online_training_cpu_e2e_v13_phase0c1_full(self) -> None:
        from v12_online_train import V12Config, run_v12_online_training

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "v13_phase0c1_smoke"
            cfg = V12Config(
                arch="v4c",
                arch_kwargs={
                    "d_model": 64,
                    "n_heads": 2,
                    "d_ff": 128,
                    "n_stem_blocks": 1,
                    "n_axial_layers": 1,
                    "n_hist_layers": 1,
                    "n_card_layers": 1,
                },
                bf16=False,
                compile_train=False,
                compile_env=False,
                async_rollout=False,
                total_steps=4,
                batch_games=16,
                minibatch_size=32,
                steps_per_rollout=2,
                v13_mode=True,
                mixed_targets=True,
                pass_mask_frac=0.25,
                cohort_oracle=True,
                human_zoo_frac=0.30,
                human_zoo_mixed_frac=0.35,
                pfsp_beta=1.5,
                multistep_rnad_eta=0.05,
                w_rnad_kl=0.0,
                w_distill_end=0.0,
                value_target_mode="td_lambda_mc",
                value_mc_blend=0.50,
                trick_stratified_adv=True,
                w_aux_hand_pts=0.50,
                w_aux_moon_brier=0.35,
                aux_hidden_dim=32,
                league_snapshot_every=2,
                exact_dp_every=100,
                eval_every=4,
                self_val_games=8,
                ckpt_every=2,
                log_every=2,
                profile_steady=False,
                resume="never",
                models_dir=str(REPO_ROOT / "models"),
                core_dir=str(REPO_ROOT / "src" / "core"),
                out_dir=str(out_dir),
                seed=123,
            )
            summ = run_v12_online_training(cfg)
            self.assertEqual(summ["steps_completed"], 4)
            self.assertEqual(summ["throughput"]["nan_steps"], 0)
            self.assertEqual(summ["arch_meta"]["config"]["util_res_flags"], 1)
            self.assertEqual(summ["arch_meta"]["config"]["grid_feat_dim"], 20)
            self.assertTrue(summ["v13_league"]["v13_mode"])
            self.assertTrue(summ["v13_league"]["mixed_targets"])
            self.assertTrue(summ["v13_league"]["cohort_oracle"])
            self.assertAlmostEqual(summ["v13_league"]["pass_mask_frac"], 0.25, places=6)
            self.assertAlmostEqual(summ["v13_league"]["w_rnad_kl"], 0.0, places=6)

            ckpt = torch.load(out_dir / "latest_v12.pt", map_location="cpu", weights_only=False)
            self.assertEqual(ckpt["oracle"]["in_proj.weight"].shape[1], 536)

            # Verify clean resume with 536-dim oracle + v13_mode + aux_heads
            cfg2 = V12Config(**{**cfg.__dict__, "total_steps": 6, "eval_every": 6, "resume": "auto"})
            summ2 = run_v12_online_training(cfg2)
            self.assertEqual(summ2["steps_completed"], 6)
            self.assertEqual(summ2["throughput"]["nan_steps"], 0)

    def test_v14_elite_gm1850_clone_refresh_and_zero_leakage(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            spec_jsonl = td_p / "spectated_v14.jsonl"
            uids = _make_synthetic_spectator_jsonl(spec_jsonl, n_hands=20, seed=101)
            locked_uids = uids[:4]
            val_manifest = td_p / "locked_val.json"
            val_manifest.write_text(json.dumps({"locked_val_uids": locked_uids}), encoding="utf-8")

            res = refresh_gm_human_clones(
                input_paths=[spec_jsonl],
                val_manifest_path=val_manifest,
                init_play_path=REPO_ROOT / "models" / "play.ihbn",
                out_dir=td_p / "v14_gm_out",
                min_elo=1700,
                extra_gm_min_elos=(1850,),
                train_elo_zoo=True,
                min_elo_fallback_rows=1,
                val_min_elo_rows=1,
                cd_symmetry_aug=True,
                steps=2,
                batch_size=8,
                eval_every=2,
                ema_decay=0.95,
                calibrate_temp=False,
                qat=False,
                device_str="cpu",
                seed=42,
            )
            self.assertEqual(res["zero_leakage_overlap"], 0)
            # 3-clone Elo zoo stays exact while extra GM1850 clone is trained cleanly alongside GM1700
            self.assertEqual(len(res["elo_zoo_summaries"]), 3)
            self.assertIn("gm1850", res["extra_gm_summaries"])
            gm1850_path = Path(res["artifacts"]["extra_gm_play_ihbns"]["gm1850"])
            self.assertTrue(gm1850_path.is_file())
            self.assertEqual(gm1850_path.name, "human_meta_play_gm1850.ihbn")
            _ = frozen_ihbn(gm1850_path.read_bytes(), torch.device("cpu"))

    def test_v14_search_calibrated_preset_and_policy_anchor_smoke(self) -> None:
        from v12_online_train import V12Config, build_v12_config_from_args, parse_args, run_v12_online_training

        # 1) CLI preset --search-calibrated (and alias --v14)
        cfg_sc = build_v12_config_from_args(parse_args(["--search-calibrated"]))
        self.assertTrue(cfg_sc.search_calibrated)
        self.assertTrue(cfg_sc.v13_mode)
        self.assertTrue(cfg_sc.mixed_targets)
        self.assertTrue(cfg_sc.cohort_oracle)
        self.assertAlmostEqual(cfg_sc.w_anchor_policy_kl, 0.35, places=6)
        self.assertAlmostEqual(cfg_sc.w_ppo, 0.25, places=6)
        self.assertAlmostEqual(cfg_sc.w_entropy, 0.020, places=6)
        self.assertAlmostEqual(cfg_sc.real_playok_frac, 0.06, places=6)
        self.assertAlmostEqual(cfg_sc.w_rnad_kl, 0.0, places=6)
        self.assertAlmostEqual(cfg_sc.w_distill_start, 0.20, places=6)
        self.assertAlmostEqual(cfg_sc.w_distill_end, 0.05, places=6)

        cfg_v14_alias = build_v12_config_from_args(parse_args(["--v14", "--w-anchor-policy-kl", "0.5"]))
        self.assertTrue(cfg_v14_alias.search_calibrated)
        self.assertAlmostEqual(cfg_v14_alias.w_anchor_policy_kl, 0.50, places=6)

        # 2) End-to-end CPU smoke: train 2 steps to produce a warm-start ckpt, then run --search-calibrated
        #    warm-started from that ckpt with frozen ws_policy_anchor active!
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            tiny_arch = {
                "d_model": 64,
                "n_heads": 2,
                "d_ff": 128,
                "n_stem_blocks": 1,
                "n_axial_layers": 1,
                "n_hist_layers": 1,
                "n_card_layers": 1,
            }
            base_dir = td_p / "base_v12"
            base_cfg = V12Config(
                arch="v4c",
                arch_kwargs=tiny_arch,
                bf16=False,
                compile_train=False,
                compile_env=False,
                async_rollout=False,
                total_steps=2,
                batch_games=16,
                minibatch_size=32,
                steps_per_rollout=2,
                exact_dp_every=100,
                eval_every=2,
                self_val_games=8,
                ckpt_every=2,
                log_every=2,
                profile_steady=False,
                resume="never",
                models_dir=str(REPO_ROOT / "models"),
                core_dir=str(REPO_ROOT / "src" / "core"),
                out_dir=str(base_dir),
                seed=77,
            )
            s_base = run_v12_online_training(base_cfg)
            self.assertEqual(s_base["throughput"]["nan_steps"], 0)
            ws_ckpt = base_dir / "latest_v12.pt"
            self.assertTrue(ws_ckpt.is_file())

            v14_dir = td_p / "v14_sc"
            v14_cfg = V12Config(
                arch="v4c",
                arch_kwargs=tiny_arch,
                bf16=False,
                compile_train=False,
                compile_env=False,
                async_rollout=False,
                total_steps=3,
                batch_games=16,
                minibatch_size=32,
                steps_per_rollout=2,
                search_calibrated=True,
                v13_mode=True,
                mixed_targets=True,
                pass_mask_frac=0.15,
                cohort_oracle=True,
                human_zoo_frac=0.30,
                pfsp_beta=1.5,
                multistep_rnad_eta=0.05,
                w_rnad_kl=0.0,
                w_ppo=0.25,
                w_entropy=0.020,
                w_anchor_policy_kl=0.35,
                anchor_policy_temp=1.0,
                w_distill_start=0.20,
                w_distill_end=0.05,
                value_target_mode="td_lambda_mc",
                trick_stratified_adv=True,
                w_aux_hand_pts=0.50,
                w_aux_moon_brier=0.35,
                aux_hidden_dim=32,
                exact_dp_every=100,
                eval_every=3,
                self_val_games=8,
                ckpt_every=3,
                log_every=1,
                profile_steady=False,
                resume="never",
                warm_start_ckpt=str(ws_ckpt),
                models_dir=str(REPO_ROOT / "models"),
                core_dir=str(REPO_ROOT / "src" / "core"),
                out_dir=str(v14_dir),
                seed=88,
            )
            s_v14 = run_v12_online_training(v14_cfg)
            self.assertEqual(s_v14["steps_completed"], 3)
            self.assertEqual(s_v14["throughput"]["nan_steps"], 0)
            self.assertTrue(s_v14["v13_league"]["search_calibrated"])
            self.assertTrue(s_v14["v13_league"]["ws_policy_anchor_active"])
            self.assertAlmostEqual(s_v14["v13_league"]["w_anchor_policy_kl"], 0.35, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
