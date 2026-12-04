"""IronHeart V4 Card-Attention Transformer H100 Benchmark & Pilot Trainer.

Measures:
  1. Real H100 BF16 FlashAttention forward + backward throughput (`pos/sec`, VRAM GB, MFU%)
     for `PlayBeliefTransformerV4` (6.71M Teacher) & `PlayNetV4Student` (3.99M Unified Student).
  2. Real-vs-v10 accuracy pilot: trains `PlayBeliefTransformerV4` briefly on GPU self-play
     trajectories (with exact outcome utility + hidden-hand ground truth) and evaluates
     on held-out self-play validation states (belief NLL, Q♠ Brier, value utility MSE vs v10).

Launch from repo root (on macbook):
    uv run --with modal modal run ml/modal_v4_pilot.py --train-steps 150
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_LOCAL = REPO_ROOT / "models"

app = modal.App("ironheart-v4-pilot")
vol = modal.Volume.from_name("ironheart-v7-gpu", create_if_missing=True)

_base_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("build-essential")
    .pip_install("torch==2.6.0", "numpy==2.2.3")
    .env(
        {
            "TORCHINDUCTOR_CACHE_DIR": "/vol/.cache/inductor",
            "TRITON_CACHE_DIR": "/vol/.cache/triton",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "PYTHONUNBUFFERED": "1",
        }
    )
    .add_local_dir(
        str(REPO_ROOT / "ml"),
        remote_path="/app/ml",
        ignore=[
            ".venv", "__pycache__", "data", "checkpoints", "opt_reviews",
            "*.pyc", "*.pt", "*.ihbn", ".DS_Store", ".pytest_cache",
        ],
    )
    .add_local_file(
        str(REPO_ROOT / "src" / "core" / "utility_table_shared_first.bin"),
        remote_path="/app/src/core/utility_table_shared_first.bin",
    )
    .add_local_file(
        str(REPO_ROOT / "src" / "core" / "utility_table.bin"),
        remote_path="/app/src/core/utility_table.bin",
    )
    .add_local_file(
        str(REPO_ROOT / "src" / "core" / "utility_table_pairwise.bin"),
        remote_path="/app/src/core/utility_table_pairwise.bin",
    )
    .add_local_dir(
        str(MODELS_LOCAL),
        remote_path="/app/models",
        ignore=["*.pt", "*.tmp", ".DS_Store"],
    )
)


@app.function(image=_base_image, gpu="H100", timeout=1200, volumes={"/vol": vol})
def run_v4_pilot_h100(
    train_steps: int = 150,
    bench_bs: int = 1024,
    seed: int = 42,
    all_plies: bool = False,
    playok_blend: float = 0.0,
    skip_bench: bool = False,
) -> dict:
    sys.path.insert(0, "/app/ml")
    import numpy as np
    import torch
    import torch.nn.functional as F

    from arch_v4_transformer import (
        DistillationLossV4,
        PlayBeliefTransformerV4,
        PlayNetV4Student,
        V4StudentConfig,
        V4TeacherConfig,
        count_parameters,
        estimate_student_budget,
        estimate_teacher_flops,
        extract_v4_teacher_inputs_from_state,
    )
    from gpu_belief_dp import exact_dp_belief_loss_gpu
    from gpu_env import (
        _EnvTables,
        apply_passes_gpu,
        deal_hands_gpu,
        encode_pass_obs_gpu,
        encode_play_obs_gpu,
        legal_mask_gpu,
        step_gpu,
    )
    from gpu_models import frozen_ihbn
    from gpu_utility import GPUUtilityTable
    from v9_train import expected_u01_empty_table_gpu

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(seed)

    dev = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[v4-pilot] GPU={gpu_name}", flush=True)

    t_cfg = V4TeacherConfig()
    s_cfg = V4StudentConfig()
    teacher = PlayBeliefTransformerV4(t_cfg).to(dev)
    student = PlayNetV4Student(s_cfg).to(dev)

    play_v10 = frozen_ihbn(Path("/app/models/play.ihbn").read_bytes(), dev)
    pass_v10 = frozen_ihbn(Path("/app/models/pass.ihbn").read_bytes(), dev)
    bel_v10 = frozen_ihbn(Path("/app/models/belief.ihbn").read_bytes(), dev)
    util_tbl = GPUUtilityTable("/app/src/core").to(dev)
    tb = _EnvTables.get(dev)

    @torch.no_grad()
    def _collect_batch(B: int, target_ply: int, gen: torch.Generator):
        pre, pdir, mscores = deal_hands_gpu(B, dev, rules_id=3, target_score=75, generator=gen)
        passes = torch.zeros((B, 4, 3), device=dev, dtype=torch.long)
        for seat in range(4):
            h52, g54, hc13 = encode_pass_obs_gpu(pre, seat, pdir, mscores, target_score=75, rules_id=2)
            best_t = pass_v10(h52, g54, hc13, pdir).argmax(dim=1)
            passes[:, seat, :] = hc13.gather(1, tb.triples[best_t])
        st = apply_passes_gpu(pre, pdir, passes, mscores, rules_id=3, target_score=75)
        snap = None
        for ply in range(52):
            legal = legal_mask_gpu(st)
            d208, s106, tac24, _ = encode_play_obs_gpu(st, seat=None, legal_mask=legal, out_known=True, in_known=True)
            if ply == target_ply:
                actor = st.current_actor
                rel_seats = (actor[:, None] + torch.arange(4, device=dev)[None, :]) & 3
                my_hand = st.hands[torch.arange(B, device=dev), actor]
                unseen = (~my_hand) & (~st.played_bool)
                rel_owner = ((st.card_owner_abs.long() - actor[:, None]) & 3) - 1
                owner = torch.where(unseen, rel_owner, -1).to(torch.int8)
                v10_pol, v10_val = play_v10(d208, s106, tac24, policy_only=False)
                if target_ply % 4 == 0:
                    h_rel = st.hearts_taken.gather(1, rel_seats)
                    q_abs = st.queen_captor
                    q_done_rel = torch.where(q_abs >= 0, (q_abs - actor) & 3, torch.full_like(q_abs, -1))
                    scores_rel = st.match_scores.gather(1, rel_seats)
                    v10_u = expected_u01_empty_table_gpu(
                        v10_val, h_rel, q_done_rel, scores_rel, util_tbl, target_score=75, rules_id=3, n_draws=16, generator=gen
                    )
                else:
                    v10_u = torch.full((B, 4), 0.25, device=dev, dtype=torch.float32)
                t_in, tr_sp = extract_v4_teacher_inputs_from_state(
                    st, seat=None, legal_mask=legal, tactical_24=tac24, base_u=v10_u
                )
                c_sp = s106[:, :52]
                is_dom = (c_sp >= 208) & (c_sp < 572)
                dom_u8 = torch.where(is_dom, c_sp - tb.card_dom_base[None, :], 0).to(torch.uint8)
                snap = {
                    "t_in": t_in, "tr_sp": tr_sp, "d208": d208, "s106": s106, "tac24": tac24,
                    "legal": legal, "owner": owner, "dom_u8": dom_u8, "actor": actor.clone(),
                    "v10_pol": v10_pol, "v10_u": v10_u, "rel_seats": rel_seats.clone(),
                    "is_empty_table": (target_ply % 4 == 0),
                }
            pol, _ = play_v10(d208, s106, tac24, policy_only=True)
            act = pol.masked_fill(~legal, -1e9).argmax(dim=1)
            step_gpu(st, act)
        # Terminal exact utility rotated to snap["actor"]
        term_u_abs = util_tbl.u01_hand_outcome(st.match_scores, st.hand_points, target_score=75, rules_id=3)
        snap["gt_u"] = term_u_abs.gather(1, snap["rel_seats"])
        return snap

    gen = torch.Generator(device=dev).manual_seed(seed)
    t_fwd_pps = t_train_pps = t_compiled_train_pps = s_fwd_pps = 0.0
    peak_vram_gb = achieved_mfu = compiled_mfu = 0.0

    if not skip_bench:
        bench_snap = _collect_batch(bench_bs, target_ply=24, gen=gen)

        # 1. H100 BF16 Throughput Benchmark (Teacher forward & train, Student forward)
        def _bench_fn(fn, iters: int = 20, warmup: int = 5) -> float:
            for _ in range(warmup):
                fn()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            for _ in range(iters):
                fn()
            torch.cuda.synchronize()
            return (iters * bench_bs) / (time.perf_counter() - t0)

        opt_t = torch.optim.AdamW(teacher.parameters(), lr=3e-4, weight_decay=1e-2)
        torch.cuda.reset_peak_memory_stats()

        @torch.no_grad()
        def _t_fwd():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                teacher(bench_snap["t_in"])

        def _t_train():
            opt_t.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = teacher(bench_snap["t_in"])
                loss = (out.utility_pred.float() - bench_snap["gt_u"]).square().mean()
            loss.backward()
            opt_t.step()

        @torch.no_grad()
        def _s_fwd():
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                student(
                    bench_snap["d208"], bench_snap["s106"], bench_snap["tac24"],
                    trick_rel_sparse=bench_snap["tr_sp"],
                    score_ctx=bench_snap["t_in"].score_ctx,
                    base_u=bench_snap["v10_u"],
                    legal_mask=bench_snap["legal"],
                    domain_mask=bench_snap["t_in"].domain_mask,
                )

        t_fwd_pps = _bench_fn(_t_fwd)
        t_train_pps = _bench_fn(_t_train)
        peak_vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3)
        s_fwd_pps = _bench_fn(_s_fwd)

        # Also benchmark torch.compile BF16 training throughput
        try:
            teacher_c = torch.compile(PlayBeliefTransformerV4(t_cfg).to(dev))
            opt_tc = torch.optim.AdamW(teacher_c.parameters(), lr=3e-4, weight_decay=1e-2, fused=True)

            def _tc_train():
                opt_tc.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = teacher_c(bench_snap["t_in"])
                    loss = (out.utility_pred.float() - bench_snap["gt_u"]).square().mean()
                loss.backward()
                opt_tc.step()

            t_compiled_train_pps = _bench_fn(_tc_train, iters=20, warmup=3)
            del teacher_c, opt_tc
        except Exception as exc:
            print(f"[v4-bench] torch.compile skipped: {exc}", flush=True)

        flops_est = estimate_teacher_flops(t_cfg, hist_len=24)
        achieved_mfu = (t_train_pps * flops_est["train_mflops"] * 1e6) / 989e12 * 100.0
        compiled_mfu = (t_compiled_train_pps * flops_est["train_mflops"] * 1e6) / 989e12 * 100.0
        print(
            f"[v4-bench] Teacher B={bench_bs}: eager_fwd={t_fwd_pps:,.0f} | eager_train={t_train_pps:,.0f} ({achieved_mfu:.1f}% MFU) "
            f"| compiled_train={t_compiled_train_pps:,.0f} ({compiled_mfu:.1f}% MFU, {peak_vram_gb:.2f} GB VRAM) "
            f"| Student fwd={s_fwd_pps:,.0f} pos/s",
            flush=True,
        )

    # 2. Mini-Pilot: Train V4 Teacher Utility Residual + Belief Head on mid-hand states vs v10 baseline
    val_gen = torch.Generator(device=dev).manual_seed(seed + 777)
    val_snaps = [_collect_batch(512, target_ply=p, gen=val_gen) for p in (12, 24, 36)]

    @torch.no_grad()
    def _eval_v10_and_v4():
        teacher.eval()
        v10_umse, v4_umse, v10_bnll, v4_bnll, v10_qsb, v4_qsb = [], [], [], [], [], []
        for sn in val_snaps:
            v10_umse.append(float((sn["v10_u"] - sn["gt_u"]).square().mean().item()))
            b10 = bel_v10(sn["d208"], sn["s106"])
            _, i10 = exact_dp_belief_loss_gpu(b10, sn["owner"], sn["dom_u8"], return_marginals=True)
            v10_bnll.append(float(i10["per_card_nll"]))
            v10_qsb.append(float(i10["qs_brier"]))
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = teacher(sn["t_in"])
            v4_umse.append(float((out.utility_pred.float() - sn["gt_u"]).square().mean().item()))
            _, i4 = exact_dp_belief_loss_gpu(
                out.belief_logits.float().reshape(-1, 156), sn["owner"], sn["dom_u8"], return_marginals=True
            )
            v4_bnll.append(float(i4["per_card_nll"]))
            v4_qsb.append(float(i4["qs_brier"]))
        return {
            "v10_util_mse": round(float(np.mean(v10_umse)), 6),
            "v4_util_mse": round(float(np.mean(v4_umse)), 6),
            "v10_belief_nll": round(float(np.mean(v10_bnll)), 5),
            "v4_belief_nll": round(float(np.mean(v4_bnll)), 5),
            "v10_qs_brier": round(float(np.mean(v10_qsb)), 5),
            "v4_qs_brier": round(float(np.mean(v4_qsb)), 5),
        }

    @torch.no_grad()
    def _eval_playok_wild_val():
        import hashlib
        from playok_wild_eval import build_playok_batch_state, load_clean_playok_hands
        hands, _, _ = load_clean_playok_hands("/vol/data/live_hands_all.jsonl")
        val_hands = [
            h for h in hands
            if (int.from_bytes(hashlib.sha256(f"42:{h.hand_uid}".encode()).digest()[:8], "little") / float(1 << 64)) < 0.20
        ]
        st, play_cards, _, _ = build_playok_batch_state(val_hands, dev, rules_id=3)
        N = len(val_hands)
        b_idx = torch.arange(N, device=dev)
        seat0 = torch.zeros((N,), device=dev, dtype=torch.long)
        teacher.eval()
        tot_free = 0.0
        v10_jnll = 0.0
        v4_jnll = 0.0
        v10_qsb_sum, v4_qsb_sum, q_n = 0.0, 0.0, 0.0
        for ply in range(48):
            actor = st.current_actor
            s0_turn = (actor == 0)
            if s0_turn.any():
                legal = legal_mask_gpu(st)
                d208, s106, tac24, _ = encode_play_obs_gpu(st, seat=seat0, legal_mask=legal, out_known=True, in_known=True)
                t_in, _ = extract_v4_teacher_inputs_from_state(st, seat=seat0, legal_mask=legal, tactical_24=tac24)
                my_h = st.hands[b_idx, seat0]
                unseen = (~my_h) & (~st.played_bool)
                rel_own = (st.card_owner_abs.long() & 3) - 1
                owner = torch.where(unseen, rel_own, -1).to(torch.int8)
                c_sp = s106[:, :52]
                is_dom = (c_sp >= 208) & (c_sp < 572)
                dom_u8 = torch.where(is_dom, c_sp - tb.card_dom_base[None, :], 0).to(torch.uint8)
                idx = s0_turn.nonzero(as_tuple=False).squeeze(-1)
                b10 = bel_v10(d208[idx], s106[idx])
                _, i10 = exact_dp_belief_loss_gpu(b10, owner[idx], dom_u8[idx], return_marginals=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    out = teacher(t_in)
                b4 = out.belief_logits.float().reshape(N, 156)[idx]
                _, i4 = exact_dp_belief_loss_gpu(b4, owner[idx], dom_u8[idx], return_marginals=True)
                n_free = float(((dom_u8[idx] != 0) & (dom_u8[idx] != 1) & (dom_u8[idx] != 2) & (dom_u8[idx] != 4)).sum().item())
                n_q = float(i10.get("qs_n", 0))
                tot_free += n_free
                v10_jnll += float(i10["per_card_nll"]) * n_free
                v4_jnll += float(i4["per_card_nll"]) * n_free
                v10_qsb_sum += float(i10["qs_brier"]) * n_q
                v4_qsb_sum += float(i4["qs_brier"]) * n_q
                q_n += n_q
            step_gpu(st, play_cards[:, ply])
        return {
            "n_val_hands": N,
            "v10_wild_dp_nll": round(v10_jnll / max(tot_free, 1.0), 5),
            "v4_wild_dp_nll": round(v4_jnll / max(tot_free, 1.0), 5),
            "v10_wild_qs_brier": round(v10_qsb_sum / max(q_n, 1.0), 5),
            "v4_wild_qs_brier": round(v4_qsb_sum / max(q_n, 1.0), 5),
        }

    @torch.no_grad()
    def _build_playok_train_cache():
        import hashlib
        from playok_wild_eval import build_playok_batch_state, load_clean_playok_hands
        hands, _, _ = load_clean_playok_hands("/vol/data/live_hands_all.jsonl")
        train_hands = [
            h for h in hands
            if (int.from_bytes(hashlib.sha256(f"42:{h.hand_uid}".encode()).digest()[:8], "little") / float(1 << 64)) >= 0.20
        ]
        st, play_cards, _, _ = build_playok_batch_state(train_hands, dev, rules_id=3)
        N = len(train_hands)
        b_idx = torch.arange(N, device=dev)
        seat0 = torch.zeros((N,), device=dev, dtype=torch.long)
        cache = {}
        for ply in range(48):
            legal = legal_mask_gpu(st)
            _, _, tac24, _ = encode_play_obs_gpu(st, seat=seat0, legal_mask=legal, out_known=True, in_known=True)
            t_in, _ = extract_v4_teacher_inputs_from_state(st, seat=seat0, legal_mask=legal, tactical_24=tac24)
            my_h = st.hands[b_idx, seat0]
            unseen = (~my_h) & (~st.played_bool)
            rel_own = (st.card_owner_abs.long() & 3) - 1
            owner = torch.where(unseen, rel_own, -1).to(torch.int8)
            cache[ply] = (t_in, owner)
            step_gpu(st, play_cards[:, ply])
        print(f"[v4-pilot] Cached {N} strictly disjoint PlayOK train hands x 48 plies", flush=True)
        return cache

    playok_cache = _build_playok_train_cache() if playok_blend > 0.0 else None

    # Re-init teacher cleanly for pilot training (fused AdamW + cosine schedule)
    teacher = PlayBeliefTransformerV4(t_cfg).to(dev)
    opt_t = torch.optim.AdamW(teacher.parameters(), lr=6e-4, weight_decay=1e-2, fused=True)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt_t, T_max=max(1, train_steps), eta_min=5e-5)
    t_pilot0 = time.time()
    for step in range(1, train_steps + 1):
        if all_plies:
            ply = int((step - 1) % 48)
        else:
            ply = int(((step - 1) % 9) + 2) * 4  # empty-table plies 8, 12, ..., 40
        sn = _collect_batch(1024, target_ply=ply, gen=gen)
        teacher.train()
        opt_t.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            out = teacher(sn["t_in"])
        # Direct utility MSE (empty-table plies) + per-card masked belief CE + policy distillation from v10
        u_loss = (out.utility_pred.float() - sn["gt_u"]).square().mean() if sn["is_empty_table"] else out.utility_pred.float().sum() * 0.0
        bel = out.belief_logits.float()
        dom = sn["t_in"].domain_mask
        unc = dom.sum(dim=-1) >= 2
        own = sn["owner"].long()
        valid_c = unc & (own >= 0) & (own < 3)
        b_logp = F.log_softmax(bel.masked_fill(~dom, -1e9), dim=-1)
        b_nll = -b_logp.gather(2, own.clamp(0, 2).unsqueeze(-1)).squeeze(-1)
        b_loss = (b_nll * valid_c.float()).sum() / valid_c.float().sum().clamp_min(1.0)
        p_kl = DistillationLossV4.masked_kl_divergence(out.policy_logits, sn["v10_pol"], sn["legal"]).mean()
        loss = (10.0 * u_loss if sn["is_empty_table"] else 0.0) + b_loss + 0.5 * p_kl
        if playok_cache is not None and playok_blend > 0.0:
            pk_tin, pk_own = playok_cache[ply]
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                pk_out = teacher(pk_tin)
            pk_bel = pk_out.belief_logits.float()
            pk_dom = pk_tin.domain_mask
            pk_unc = pk_dom.sum(dim=-1) >= 2
            pk_own_l = pk_own.long()
            pk_valid = pk_unc & (pk_own_l >= 0) & (pk_own_l < 3)
            pk_logp = F.log_softmax(pk_bel.masked_fill(~pk_dom, -1e9), dim=-1)
            pk_nll = -pk_logp.gather(2, pk_own_l.clamp(0, 2).unsqueeze(-1)).squeeze(-1)
            pk_loss = (pk_nll * pk_valid.float()).sum() / pk_valid.float().sum().clamp_min(1.0)
            loss = loss + playok_blend * pk_loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
        opt_t.step()
        sched.step()
        if step % 200 == 0 or step == train_steps:
            ev = _eval_v10_and_v4()
            wev = _eval_playok_wild_val()
            print(f"  [v4-pilot step {step:4d}/{train_steps}] self={json.dumps(ev)} wild={json.dumps(wev)}", flush=True)

    final_ev = _eval_v10_and_v4()
    wild_ev = _eval_playok_wild_val()
    print(f"[v4-wild-eval] {json.dumps(wild_ev)}", flush=True)
    summary = {
        "gpu": gpu_name,
        "all_plies": all_plies,
        "playok_blend": playok_blend,
        "teacher_params": count_parameters(teacher),
        "student_params": count_parameters(student),
        "student_ihbn_bytes": student.ihbn_v4_size_bytes(),
        "student_budget": estimate_student_budget(s_cfg),
        "h100_bench": {
            "batch_size": bench_bs,
            "teacher_fwd_pos_per_sec": round(t_fwd_pps, 1),
            "teacher_train_pos_per_sec": round(t_train_pps, 1),
            "teacher_train_bf16_mfu_pct": round(achieved_mfu, 2),
            "teacher_compiled_train_pos_per_sec": round(t_compiled_train_pps, 1),
            "teacher_compiled_bf16_mfu_pct": round(compiled_mfu, 2),
            "peak_vram_gb": round(peak_vram_gb, 3),
            "student_fwd_pos_per_sec": round(s_fwd_pps, 1),
        },
        "pilot_steps": train_steps,
        "pilot_sec": round(time.time() - t_pilot0, 2),
        "pilot_eval": final_ev,
        "playok_wild_val": wild_ev,
    }
    return summary


@app.local_entrypoint()
def main(
    train_steps: int = 1000,
    bench_bs: int = 2048,
    all_plies: bool = False,
    playok_blend: float = 0.0,
    skip_bench: bool = False,
):
    res = run_v4_pilot_h100.remote(
        train_steps=train_steps,
        bench_bs=bench_bs,
        all_plies=all_plies,
        playok_blend=playok_blend,
        skip_bench=skip_bench,
    )
    print(json.dumps(res, indent=2))
