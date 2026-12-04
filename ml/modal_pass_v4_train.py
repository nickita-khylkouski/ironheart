"""IronHeart V4 PassSetTransformer H100 Training, Distillation & Drop-In `.ihbn` Export.

End-to-end Modal H100 pipeline:
  1. Benchmarks `PassSetTransformerV4` (3.70M Teacher, 16-token unmasked SDPA, exact C<->D
     equivariance) on H100 BF16 with `torch.compile` + fused AdamW + exact `FlopCounterMode` MFU%.
  2. Generates massive GPU-batched counterfactual Hearts DMC rollouts (`ml/gpu_env.py`, compiled
     BF16 `v10` `play.ihbn` policy, PlayOK 75-pt WTA shared-first `rules_id=3`, CRN variance
     reduction + Empirical Bayes shrinkage, 85% neural / 15% human-meta opponents) with active
     exploration over `v10` top-K + `PassSetTransformerV4` ε-proposals + heuristic + random triples.
  3. Trains `PassSetTransformerV4` with `pass_dmc_ranking_loss` + `C<->D` symmetry augmentation
     + EMA weight averaging + validation best-checkpointing on strictly unseen held-out deals.
  4. Distills `PassSetTransformerV4` into `PassNetV4Student(bag_d=64, ctx_d=128, with_triple_res=False)`
     warm-started from shipped `v10` `pass.ihbn` (`d8ba5ee5`) over millions of fresh `C<->D`-paired
     hands + counterfactual buffer anchor + Factorized Integer-TF32 QAT finish.
  5. Exports exact `748,088 B` drop-in `.ihbn` to `/vol/v12/pass_v12_compat.ihbn` (and writes it
     locally to `/tmp/pass_v12_compat.ihbn`), then runs gold-standard held-out evaluations:
       - Counterfactual DMC Top-1 Regret & Utility Gain (`1,024` unseen deals x `W=8` x `K=16`)
       - Direct Duplicate Match-Play vs `v10` `pass.ihbn` (`8,192` unseen duplicate deals, full
         286-triple free choice, both Neural and Human-Meta tables).

Launch from repo root:
    uvx --from modal modal run ml/modal_pass_v4_train.py
"""
from __future__ import annotations

import copy
import json
import math
import os
import sys
import time
import zlib
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_LOCAL = REPO_ROOT / "models"

app = modal.App("ironheart-pass-v4-h100")
vol = modal.Volume.from_name("ironheart-v7-gpu", create_if_missing=True)

# Modal 1.x zero-rebuild caching: matches `modal_h100.py` / `modal_v12_train.py` base layers.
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
            ".venv",
            "__pycache__",
            "data",
            "checkpoints",
            "opt_reviews",
            "*.pyc",
            "*.pt",
            "*.ihbn",
            ".DS_Store",
            ".pytest_cache",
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
)

image = (
    _base_image.add_local_dir(
        str(MODELS_LOCAL),
        remote_path="/app/models",
        ignore=["*.pt", "*.tmp", ".DS_Store"],
    )
    if MODELS_LOCAL.is_dir()
    else _base_image
)


def _preflight_check() -> None:
    for fname in ("utility_table.bin", "utility_table_pairwise.bin", "utility_table_shared_first.bin"):
        p = Path("/app/src/core") / fname
        if not p.is_file() or p.stat().st_size != 107_520:
            raise RuntimeError(f"Missing/corrupt utility table: {p}")
    for fname in ("play.ihbn", "pass.ihbn"):
        p = Path("/app/models") / fname
        if not p.is_file():
            raise FileNotFoundError(f"Missing shipped baseline model: {p}")


def _h100_peak_bf16_tflops(gpu_name: str) -> float:
    up = gpu_name.upper()
    if "B200" in up:
        return 2250.0
    if "H200" in up or "SXM" in up or "H100 80GB HBM3" in up:
        return 989.0
    if "H100" in up:
        return 756.0
    if "A100" in up:
        return 312.0
    return 989.0


def _try_compile(fn, *, fullgraph: bool = False, dynamic: bool = False, mode: str | None = None, name: str = ""):
    import torch

    if mode == "none":
        return fn
    attempts: list[str | None] = [mode] if mode not in (None, "default") else []
    attempts.append(None)
    for m in attempts:
        try:
            kw: dict[str, Any] = {"fullgraph": fullgraph, "dynamic": dynamic}
            if m is not None:
                kw["mode"] = m
            return torch.compile(fn, **kw)
        except Exception as exc:
            tag = f" ({name})" if name else ""
            print(f"[pass_v4] torch.compile{tag} mode={m} failed ({exc}); falling back...", flush=True)
    return fn


def _run_pipeline(
    *,
    device_str: str = "cuda",
    models_dir: str = "/app/models",
    core_dir: str = "/app/src/core",
    out_dir: str = "/vol/v12",
    rules_id: int = 3,
    target_score: int = 75,
    # Rollout DMC parameters
    rollout_rounds: int = 400,
    pass_deals: int = 256,
    pass_worlds: int = 4,
    pass_candidates: int = 16,
    human_frac: float = 0.15,
    play_temp: float = 0.30,
    max_rollout_minutes: float = 5.5,
    # Teacher training parameters
    teacher_lr: float = 6e-4,
    teacher_min_lr: float = 3e-5,
    teacher_dropout: float = 0.05,
    online_update_every: int = 4,
    online_steps_per_burst: int = 8,
    online_batch: int = 2048,
    consolidate_steps: int = 600,
    consolidate_batch: int = 4096,
    # Distillation parameters
    distill_steps: int = 2400,
    distill_pairs_per_step: int = 1024,  # x2 C<->D mirrors = 2048 hands/step
    distill_buf_batch: int = 1024,
    distill_lr: float = 1.2e-3,
    distill_qat_frac: float = 0.35,
    # Benchmark & Evaluation parameters
    bench_batch: int = 4096,
    bench_steps: int = 80,
    val_deals: int = 1024,
    val_worlds: int = 8,
    h2h_deals: int = 8192,
    compile_models: bool = True,
    seed: int = 2026,
) -> dict[str, Any]:
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    for p in ("/app/ml", str(Path(__file__).resolve().parent)):
        if Path(p).is_dir() and p not in sys.path:
            sys.path.insert(0, p)

    import ihbn as ihbn_mod
    import obs as obs_mod
    from gpu_env import (
        _EnvTables,
        _step_core,
        apply_passes_gpu,
        deal_hands_gpu,
        encode_pass_obs_gpu,
        encode_play_obs_gpu,
        heuristic_pass_gpu,
        heuristic_play_gpu,
        human_meta_pass_gpu,
        legal_mask_gpu,
        sample_match_scores_gpu,
        step_gpu,
    )
    from gpu_models import PassNetGPU, cached_play_qat, frozen_ihbn
    from gpu_utility import GPUUtilityTable
    from pass_v4_transformer import (
        PassDistillationLossV4,
        PassDistillLossWeights,
        PassNetV4Student,
        PassSetTransformerV4,
        PassTeacherInputs,
        PassV4StudentConfig,
        PassV4TeacherConfig,
        canonical_triple_index_of_cards,
        compute_kept_profile_24,
        count_parameters,
        extract_pass_v4_inputs,
        pass_dmc_ranking_loss,
        swap_cd_hand_and_triple_perm,
    )

    t_start = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device_str)
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        props = torch.cuda.get_device_properties(0)
        gpu_name = torch.cuda.get_device_name(0)
        peak_bf16_tflops = _h100_peak_bf16_tflops(gpu_name)
        print(
            f"[pass_v4] GPU={gpu_name} VRAM={props.total_memory / 1e9:.1f}GB "
            f"CC={props.major}.{props.minor} torch={torch.__version__} peak_bf16={peak_bf16_tflops:.0f}TF",
            flush=True,
        )
    else:
        gpu_name = "cpu"
        peak_bf16_tflops = 1.0

    amp_dtype = torch.bfloat16 if (is_cuda and torch.cuda.is_bf16_supported()) else None
    tb = _EnvTables.get(device)

    def _autocast():
        if amp_dtype is not None:
            return torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        return torch.no_grad() if not torch.is_grad_enabled() else torch.enable_grad()

    def _masked_log_softmax(logits: torch.Tensor, legal: torch.Tensor, temp: float) -> torch.Tensor:
        scaled = (logits.float() / max(1e-4, float(temp))).masked_fill(~legal, -1e9)
        return F.log_softmax(scaled, dim=1)

    def _initialize_rules_row(weight: torch.Tensor, base: int, source_rules: int, target_rules: int) -> None:
        if source_rules == 2 and target_rules == 3:
            row = base + obs_mod.GLOBAL_OFFSETS[50]
            with torch.no_grad():
                weight[row].copy_(weight[row + 2])

    # ------------------------------------------------------------------
    # Load Utility Table & Frozen Shipped v10 Anchors
    # ------------------------------------------------------------------
    util_table = GPUUtilityTable(core_dir=core_dir).to(device)
    play_raw = (Path(models_dir) / "play.ihbn").read_bytes()
    pass_raw = (Path(models_dir) / "pass.ihbn").read_bytes()
    v10_pass_crc = zlib.crc32(pass_raw) & 0xFFFFFFFF

    play_v10 = frozen_ihbn(play_raw, device)
    pass_v10 = frozen_ihbn(pass_raw, device)
    v10_pass_rid = int(pass_v10.ihbn_rules_id)
    print(
        f"[pass_v4] loaded v10 anchors: play.ihbn ({len(play_raw):,} B, rid={play_v10.ihbn_rules_id}) | "
        f"pass.ihbn ({len(pass_raw):,} B, rid={v10_pass_rid}, crc32=0x{v10_pass_crc:08x})",
        flush=True,
    )

    def _play_policy(net, d208, s106, tac24):
        return net(d208, s106, tac24, policy_only=True)[0]

    rollout_pk = pass_deals * pass_worlds * pass_candidates
    if compile_models and is_cuda:
        play_rollout_fn = _try_compile(
            _play_policy, fullgraph=True, dynamic=False, mode="reduce-overhead", name="play_v10_rollout"
        )
        play_eval_fn = _try_compile(
            _play_policy, fullgraph=True, dynamic=True, mode="default", name="play_v10_eval"
        )
        step_core_rollout = _try_compile(
            _step_core, fullgraph=True, dynamic=False, mode="reduce-overhead", name="step_core_rollout"
        )
        step_core_eval = _try_compile(
            _step_core, fullgraph=True, dynamic=True, mode="default", name="step_core_eval"
        )
    else:
        play_rollout_fn = _play_policy
        play_eval_fn = _play_policy
        step_core_rollout = _step_core
        step_core_eval = _step_core

    # Helper to construct PassTeacherInputs from flat compact buffers
    def _make_teacher_inp(hc13: torch.Tensor, pdir: torch.Tensor, scores_rel: torch.Tensor) -> PassTeacherInputs:
        B = hc13.shape[0]
        return PassTeacherInputs(
            hand_cards_13=hc13.long(),
            pass_dir=pdir.long(),
            scores_rel=scores_rel.float(),
            target_score=torch.full((B,), float(target_score), device=device, dtype=torch.float32),
            rules_id=torch.full((B,), int(rules_id), device=device, dtype=torch.long),
            allow_moon_minus_26=torch.full((B,), 0.0 if rules_id == 1 else 1.0, device=device, dtype=torch.float32),
            qs_breaks_hearts=torch.full((B,), 1.0 if rules_id == 3 else 0.0, device=device, dtype=torch.float32),
        )

    def _teacher_forward_tensors(
        model: PassSetTransformerV4,
        hc13: torch.Tensor,
        pdir: torch.Tensor,
        scores_rel: torch.Tensor,
        kp24: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        inp = _make_teacher_inp(hc13, pdir, scores_rel)
        out = model(inp, kept_profile_24=kp24)
        return out.scores, out.util_pred, out.ctx_emb

    # ------------------------------------------------------------------
    # Phase 0: Exact FLOPs, C<->D Equivariance & Peak H100 BF16 MFU% Bench
    # ------------------------------------------------------------------
    print("\n=== Phase 0: PassSetTransformerV4 Exact FLOPs, Equivariance & H100 MFU% ===", flush=True)
    t_cfg = PassV4TeacherConfig(dropout=teacher_dropout)
    bench_teacher = PassSetTransformerV4(t_cfg).to(device)
    teacher_params = count_parameters(bench_teacher)
    print(
        f"[pass_v4] PassSetTransformerV4 params={teacher_params:,} "
        f"(d_model={t_cfg.d_model}, n_heads={t_cfg.n_heads}, d_ff={t_cfg.d_ff}, n_layers={t_cfg.n_layers})",
        flush=True,
    )

    # 0a) Exact GPU C<->D equivariance check in strict IEEE FP32 (temporarily disable TF32)
    bench_teacher.eval()
    if is_cuda:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    with torch.no_grad():
        eq_hands, eq_dir, eq_scores = deal_hands_gpu(
            64, device, rules_id=rules_id, target_score=target_score,
            pass_dir=torch.randint(0, 3, (64,), device=device, dtype=torch.long),
        )
        eq_inp, _, _, eq_hc13 = extract_pass_v4_inputs(
            eq_hands, 0, eq_dir, eq_scores, target_score=target_score, rules_id=rules_id
        )
        sw_hc13, _, tri_perm = swap_cd_hand_and_triple_perm(eq_hc13)
        eq_out1 = bench_teacher(eq_inp)
        eq_inp2 = _make_teacher_inp(sw_hc13, eq_dir, eq_scores)
        eq_out2 = bench_teacher(eq_inp2)
        cd_equiv_err = float((eq_out2.scores.gather(1, tri_perm) - eq_out1.scores).abs().max().item())
        print(f"[pass_v4] GPU strict-FP32 C<->D equivariance max_abs_err = {cd_equiv_err:.3e}", flush=True)
        assert cd_equiv_err < 1e-4, f"C<->D equivariance broken: {cd_equiv_err}"
    if is_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

    # 0b) Exact FLOPs per deal (forward + backward) via FlopCounterMode
    bench_teacher.train()
    flops_per_deal_fwd_bwd = 0.0
    try:
        from torch.utils.flop_counter import FlopCounterMode

        B_fl = 64
        fl_hands, fl_dir, fl_scores = deal_hands_gpu(
            B_fl, device, rules_id=rules_id, target_score=target_score,
            pass_dir=torch.randint(0, 3, (B_fl,), device=device, dtype=torch.long),
        )
        _, _, fl_hc13 = encode_pass_obs_gpu(fl_hands, 0, fl_dir, fl_scores, target_score=target_score, rules_id=rules_id)
        fl_kp = compute_kept_profile_24(fl_hc13)
        fl_cand = torch.arange(pass_candidates, device=device, dtype=torch.long).unsqueeze(0).expand(B_fl, pass_candidates)
        fl_eff = torch.randn((B_fl, pass_candidates), device=device, dtype=torch.float32) * 0.02

        with FlopCounterMode(display=False) as fc:
            scores_fl, util_fl, _ = _teacher_forward_tensors(bench_teacher, fl_hc13, fl_dir, fl_scores, fl_kp)
            loss_fl = pass_dmc_ranking_loss(scores_fl, fl_cand, fl_eff, util_pred_286=util_fl)
            loss_fl.backward()
        total_flops = float(fc.get_total_flops())
        flops_per_deal_fwd_bwd = total_flops / float(B_fl)
        bench_teacher.zero_grad(set_to_none=True)
        print(
            f"[pass_v4] Exact FlopCounterMode (fwd+bwd): {flops_per_deal_fwd_bwd / 1e6:.2f} MFLOPs/deal",
            flush=True,
        )
    except Exception as exc:
        # Fallback analytical 6 * N_active estimate (~6 * 3.7M * 16 + 286-head)
        flops_per_deal_fwd_bwd = 180e6
        print(f"[pass_v4] FlopCounterMode unavailable ({exc}); fallback={flops_per_deal_fwd_bwd / 1e6:.1f} MFLOPs/deal", flush=True)

    # 0c) Timed H100 BF16 compiled throughput & MFU% benchmark
    bench_opt = torch.optim.AdamW(
        bench_teacher.parameters(),
        lr=teacher_lr,
        weight_decay=1e-2,
        betas=(0.9, 0.98),
        fused=is_cuda,
    )
    bench_fwd = (
        _try_compile(_teacher_forward_tensors, fullgraph=False, dynamic=False, mode="default", name="teacher_bench")
        if (compile_models and is_cuda)
        else _teacher_forward_tensors
    )
    bh_hands, bh_dir, bh_scores = deal_hands_gpu(
        bench_batch, device, rules_id=rules_id, target_score=target_score,
        pass_dir=torch.randint(0, 3, (bench_batch,), device=device, dtype=torch.long),
    )
    _, _, bh_hc13 = encode_pass_obs_gpu(bh_hands, 0, bh_dir, bh_scores, target_score=target_score, rules_id=rules_id)
    bh_kp = compute_kept_profile_24(bh_hc13)
    bh_cand = torch.randint(0, 286, (bench_batch, pass_candidates), device=device, dtype=torch.long)
    bh_eff = torch.randn((bench_batch, pass_candidates), device=device, dtype=torch.float32) * 0.02

    warmup_n = 12 if is_cuda else 2
    for _ in range(warmup_n):
        bench_opt.zero_grad(set_to_none=True)
        with _autocast():
            sc, ut, _ = bench_fwd(bench_teacher, bh_hc13, bh_dir, bh_scores, bh_kp)
            ls = pass_dmc_ranking_loss(sc, bh_cand, bh_eff, util_pred_286=ut)
        ls.backward()
        bench_opt.step()

    if is_cuda:
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
    t_b0 = time.perf_counter()
    for _ in range(bench_steps):
        bench_opt.zero_grad(set_to_none=True)
        with _autocast():
            sc, ut, _ = bench_fwd(bench_teacher, bh_hc13, bh_dir, bh_scores, bh_kp)
            ls = pass_dmc_ranking_loss(sc, bh_cand, bh_eff, util_pred_286=ut)
        ls.backward()
        bench_opt.step()
    if is_cuda:
        torch.cuda.synchronize()
        peak_vram_gb = torch.cuda.max_memory_allocated() / 1e9
    else:
        peak_vram_gb = 0.0
    t_b1 = time.perf_counter()
    bench_deals_per_sec = (bench_batch * bench_steps) / max(1e-6, t_b1 - t_b0)
    bench_tflops = (bench_deals_per_sec * flops_per_deal_fwd_bwd) / 1e12
    bench_mfu_pct = 100.0 * bench_tflops / peak_bf16_tflops
    print(
        f"[pass_v4] Teacher H100 BF16 Bench (B={bench_batch}): "
        f"{bench_deals_per_sec:,.0f} deals/s | {bench_tflops:.1f} TFLOP/s | "
        f"MFU={bench_mfu_pct:.2f}% (peak={peak_bf16_tflops:.0f}TF) | VRAM={peak_vram_gb:.2f}GB",
        flush=True,
    )
    del bench_teacher, bench_opt, bench_fwd, bh_hands, bh_dir, bh_scores, bh_hc13, bh_kp, bh_cand, bh_eff
    if is_cuda:
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Helpers: Pass Selection, Counterfactual Rollout & Held-Out Eval
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _score_pass_v10(pre_hands: torch.Tensor, seat: int, pdir: torch.Tensor, mscores: torch.Tensor) -> torch.Tensor:
        h52, g54, hc13 = encode_pass_obs_gpu(
            pre_hands, seat, pdir, mscores, target_score=target_score, rules_id=v10_pass_rid
        )
        with _autocast():
            return pass_v10(h52, g54, hc13, pdir).float()

    @torch.no_grad()
    def _choose_passes_v10(
        pre_hands: torch.Tensor,
        pdir: torch.Tensor,
        mscores: torch.Tensor,
        *,
        explore_eps: float = 0.05,
        seats: tuple[int, ...] = (1, 2, 3),
    ) -> torch.Tensor:
        B = pre_hands.shape[0]
        chosen = torch.zeros((B, 4, 3), device=device, dtype=torch.long)
        for s in seats:
            h52, g54, hc13 = encode_pass_obs_gpu(
                pre_hands, s, pdir, mscores, target_score=target_score, rules_id=v10_pass_rid
            )
            with _autocast():
                sc = pass_v10(h52, g54, hc13, pdir).float()
            if explore_eps > 0.0:
                gumbel = -torch.log(-torch.log(torch.rand_like(sc).clamp_(1e-6, 1.0 - 1e-6)))
                noisy = sc + gumbel * 0.04
                use_noisy = (torch.rand(B, device=device) < explore_eps).unsqueeze(1)
                sc = torch.where(use_noisy, noisy, sc)
            best_tri = sc.argmax(dim=1)
            chosen[:, s, :] = hc13.gather(1, tb.triples[best_tri])
        return chosen

    @torch.no_grad()
    def _choose_passes_teacher(
        model: PassSetTransformerV4,
        pre_hands: torch.Tensor,
        pdir: torch.Tensor,
        mscores: torch.Tensor,
        *,
        explore_eps: float = 0.05,
        seats: tuple[int, ...] = (1, 2, 3),
    ) -> torch.Tensor:
        B = pre_hands.shape[0]
        chosen = torch.zeros((B, 4, 3), device=device, dtype=torch.long)
        was_training = model.training
        model.eval()
        for s in seats:
            t_inp, _, _, hc13 = extract_pass_v4_inputs(
                pre_hands, s, pdir, mscores, target_score=target_score, rules_id=rules_id
            )
            with _autocast():
                sc = model(t_inp).scores.float()
            if explore_eps > 0.0:
                gumbel = -torch.log(-torch.log(torch.rand_like(sc).clamp_(1e-6, 1.0 - 1e-6)))
                noisy = sc + gumbel * 0.04
                use_noisy = (torch.rand(B, device=device) < explore_eps).unsqueeze(1)
                sc = torch.where(use_noisy, noisy, sc)
            best_tri = sc.argmax(dim=1)
            chosen[:, s, :] = hc13.gather(1, tb.triples[best_tri])
        if was_training:
            model.train()
        return chosen

    @torch.no_grad()
    def _select_diverse_candidates(
        pre_hands: torch.Tensor,
        pdir: torch.Tensor,
        mscores: torch.Tensor,
        hc13: torch.Tensor,
        teacher_model: PassSetTransformerV4 | None,
        *,
        K: int = 16,
    ) -> torch.Tensor:
        """Select K strictly distinct candidate triples per deal:
        mix of Teacher top-6 (with ε-Gumbel), v10 top-4, heuristic + human-meta, and random.
        """
        P = pre_hands.shape[0]
        # Random base priorities in [0, 1) fill remaining slots uniformly without duplicates.
        prio = torch.rand((P, 286), device=device, dtype=torch.float32)

        # Heuristic + Human-Meta seat-0 proposals
        heur_cards = heuristic_pass_gpu(pre_hands, pdir)[:, 0, :]
        heur_idx = canonical_triple_index_of_cards(hc13, heur_cards).unsqueeze(1)
        prio.scatter_(1, heur_idx, 10.0)

        hmeta_cards = human_meta_pass_gpu(pre_hands)[:, 0, :]
        hmeta_idx = canonical_triple_index_of_cards(hc13, hmeta_cards).unsqueeze(1)
        prio.scatter_(1, hmeta_idx, 12.0)

        # v10 top-K proposals
        v10_sc = _score_pass_v10(pre_hands, 0, pdir, mscores)
        if teacher_model is None:
            # Warmup phase: 8 top from v10 (with slight noise on 20% deals) + heuristic + human + random
            gumbel = -torch.log(-torch.log(torch.rand_like(v10_sc).clamp_(1e-6, 1.0 - 1e-6)))
            noisy = v10_sc + gumbel * 0.06
            use_n = (torch.rand(P, device=device) < 0.20).unsqueeze(1)
            v10_pick = torch.topk(torch.where(use_n, noisy, v10_sc), k=min(8, K - 4), dim=1).indices
            prio.scatter_(1, v10_pick, 100.0)
        else:
            # Active exploration: v10 top-4 (deterministic) + Teacher top-6 (25% ε-Gumbel) + random
            v10_top4 = torch.topk(v10_sc, k=4, dim=1).indices
            prio.scatter_(1, v10_top4, 50.0)

            was_training = teacher_model.training
            teacher_model.eval()
            t_inp = _make_teacher_inp(hc13, pdir, mscores)
            with _autocast():
                t_sc = teacher_model(t_inp).scores.float()
            if was_training:
                teacher_model.train()

            gumbel = -torch.log(-torch.log(torch.rand_like(t_sc).clamp_(1e-6, 1.0 - 1e-6)))
            noisy = t_sc + gumbel * 0.07
            use_n = (torch.rand(P, device=device) < 0.25).unsqueeze(1)
            t_pick = torch.topk(torch.where(use_n, noisy, t_sc), k=6, dim=1).indices
            prio.scatter_(1, t_pick, 100.0)

        return torch.topk(prio, k=K, dim=1).indices  # [P, K] strictly distinct!

    @torch.no_grad()
    def _eval_candidates_crn(
        pre_hands: torch.Tensor,
        pdir: torch.Tensor,
        mscores: torch.Tensor,
        hc13: torch.Tensor,
        cand_tri: torch.Tensor,
        *,
        W: int,
        opp_human_frac: float,
        temp: float,
        opp_teacher: PassSetTransformerV4 | None = None,
        opp_teacher_frac: float = 0.0,
        use_static_rollout_graph: bool = True,
        rng_gen: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        """Run W independent hidden worlds x K candidates with Common Random Numbers (CRN).

        Returns:
          - `effect_shrunk`: `[P, K]` Empirical-Bayes-shrunk counterfactual utility effect
          - `effect_raw`: `[P, K]` raw paired mean counterfactual utility effect
          - `mean_shrink`: float diagnostics
        """
        P, K = cand_tri.shape
        PK = P * W * K

        # Redeal opponent 39 cards independently for each of the W worlds
        keys = torch.rand((P, W, 52), device=device, generator=rng_gen).masked_fill(pre_hands[:, None, 0], 2.0)
        hidden = keys.argsort(dim=2)[:, :, :39].reshape(P * W, 3, 13)
        w_hands = pre_hands.repeat_interleave(W, dim=0)
        w_hands[:, 1:].zero_().scatter_(2, hidden, True)
        w_dir = pdir.repeat_interleave(W)
        w_scores = mscores.repeat_interleave(W, dim=0)

        # Opponents (seats 1, 2, 3)
        opp_passes = _choose_passes_v10(w_hands, w_dir, w_scores, explore_eps=0.05 if temp > 0.2 else 0.0, seats=(1, 2, 3))

        human_deals = round(P * opp_human_frac)
        human_world_start = (P - human_deals) * W
        if opp_teacher is not None and opp_teacher_frac > 0.0:
            self_deals = min(P - human_deals, round(P * opp_teacher_frac))
            if self_deals > 0:
                s_end = self_deals * W
                t_opp = _choose_passes_teacher(
                    opp_teacher, w_hands[:s_end], w_dir[:s_end], w_scores[:s_end],
                    explore_eps=0.05, seats=(1, 2, 3),
                )
                opp_passes[:s_end, 1:] = t_opp[:, 1:]

        if human_world_start < P * W:
            h_passes = human_meta_pass_gpu(w_hands[human_world_start:])
            opp_passes[human_world_start:, 1:] = h_passes[:, 1:]

        exp_hands = w_hands.repeat_interleave(K, dim=0)
        exp_dir = w_dir.repeat_interleave(K, dim=0)
        exp_scores = w_scores.repeat_interleave(K, dim=0)
        exp_passes = opp_passes.repeat_interleave(K, dim=0)

        cand_flat = cand_tri.repeat_interleave(W, dim=0).reshape(PK)
        hc13_exp = hc13.repeat_interleave(W * K, dim=0)
        exp_passes[:, 0, :] = hc13_exp.gather(1, tb.triples[cand_flat])

        state = apply_passes_gpu(
            exp_hands, exp_dir, exp_passes, exp_scores,
            rules_id=rules_id, target_score=target_score,
        )
        p_fn = play_rollout_fn if (use_static_rollout_graph and PK == rollout_pk) else play_eval_fn
        s_core = step_core_rollout if (use_static_rollout_graph and PK == rollout_pk) else step_core_eval
        human_sl = slice(human_world_start * K, PK)
        human_view = state.batch_view(human_sl) if human_world_start < P * W else None

        with cached_play_qat(play_v10):
            for step in range(52):
                legal = legal_mask_gpu(state)
                if step == 0 or step >= 48:
                    act = legal.long().argmax(dim=1)
                else:
                    d208, s106, tac24, _ = encode_play_obs_gpu(
                        state, legal_mask=legal,
                        tactical_dtype=amp_dtype if amp_dtype is not None else torch.float32,
                    )
                    with _autocast():
                        pol = p_fn(play_v10, d208, s106, tac24)
                    if temp > 1e-4:
                        # Shared CRN Exp(1) noise across all K candidates of each (deal, world)!
                        u_rand = torch.rand((P * W, 1, 52), device=device, generator=rng_gen).clamp_(1e-6, 1.0 - 1e-6)
                        gumbel = -torch.log(-torch.log(u_rand))
                        logp = _masked_log_softmax(pol, legal, temp=temp)
                        sc = (logp.view(P * W, K, 52) + gumbel).view(PK, 52)
                        act = sc.masked_fill(~legal, -1e9).argmax(dim=1)
                    else:
                        act = pol.float().masked_fill(~legal, -1e9).argmax(dim=1)
                    if human_view is not None:
                        human_view.step_idx = step
                        h_act = heuristic_play_gpu(human_view, legal[human_sl], human_meta=True)
                        act[human_sl] = torch.where(human_view.current_actor == 0, act[human_sl], h_act)
                step_gpu(state, act, core=s_core)

        u_end = util_table.u01_hand_outcome(
            state.match_scores, state.hand_points, target_score=target_score, rules_id=rules_id
        )
        world_u = u_end[:, 0].view(P, W, K)
        paired = world_u - world_u.mean(dim=2, keepdim=True)
        effect_raw = paired.mean(dim=1)  # [P, K]
        if W > 1:
            noise = paired.var(dim=1).mean(dim=1, keepdim=True) / float(W)
            power = effect_raw.square().mean(dim=1, keepdim=True)
            shrink = (1.0 - noise / power.clamp_min(1e-12)).clamp(0.0, 1.0)
            effect_shrunk = effect_raw * shrink
            mean_shrink = float(shrink.mean().item())
        else:
            effect_shrunk = effect_raw
            mean_shrink = 1.0
        return effect_shrunk, effect_raw, mean_shrink

    # ------------------------------------------------------------------
    # Fixed Strictly Held-Out Validation Set (Generated BEFORE Training!)
    # ------------------------------------------------------------------
    print(f"\n=== Preparing Strictly Held-Out Validation Set ({val_deals} deals x W={val_worlds} x K={pass_candidates}) ===", flush=True)
    val_gen = torch.Generator(device=device).manual_seed(seed + 99991)
    val_pdir = torch.randint(0, 3, (val_deals,), device=device, generator=val_gen, dtype=torch.long)
    val_hands, val_pdir, val_scores = deal_hands_gpu(
        val_deals, device, rules_id=rules_id, target_score=target_score, pass_dir=val_pdir, generator=val_gen
    )
    val_h52_r3, val_g54_r3, val_hc13 = encode_pass_obs_gpu(
        val_hands, 0, val_pdir, val_scores, target_score=target_score, rules_id=rules_id
    )
    val_h52_r2, val_g54_r2, _ = encode_pass_obs_gpu(
        val_hands, 0, val_pdir, val_scores, target_score=target_score, rules_id=v10_pass_rid
    )
    val_kp24 = compute_kept_profile_24(val_hc13)

    # Validation candidate set for rapid checkpoint selection (v10 top-8 + heur + human + random)
    val_cand_base = _select_diverse_candidates(val_hands, val_pdir, val_scores, val_hc13, None, K=pass_candidates)
    # Evaluate in chunks of 128 deals so memory stays light
    val_eff_chunks = []
    val_raw_chunks = []
    for s0 in range(0, val_deals, 128):
        s1 = min(val_deals, s0 + 128)
        ef_s, ef_r, _ = _eval_candidates_crn(
            val_hands[s0:s1], val_pdir[s0:s1], val_scores[s0:s1], val_hc13[s0:s1], val_cand_base[s0:s1],
            W=val_worlds, opp_human_frac=human_frac, temp=0.25,
            use_static_rollout_graph=False, rng_gen=val_gen,
        )
        val_eff_chunks.append(ef_s)
        val_raw_chunks.append(ef_r)
    val_eff_base = torch.cat(val_eff_chunks, dim=0)
    val_raw_base = torch.cat(val_raw_chunks, dim=0)

    def _eval_scores_on_dmc_set(
        scores_286: torch.Tensor,
        cand_tri: torch.Tensor,
        raw_effect: torch.Tensor,
    ) -> dict[str, float]:
        cand_sc = scores_286.float().gather(1, cand_tri)  # [N, K]
        pred_best = cand_sc.argmax(dim=1)                 # [N]
        ora_best = raw_effect.argmax(dim=1)               # [N]
        picked_u = raw_effect.gather(1, pred_best.unsqueeze(1)).squeeze(1)
        ora_u = raw_effect.gather(1, ora_best.unsqueeze(1)).squeeze(1)
        regret = ora_u - picked_u
        top3_pred = torch.topk(cand_sc, k=3, dim=1).indices
        ora_in_top3 = (top3_pred == ora_best.unsqueeze(1)).any(dim=1).float().mean()
        # Mean Spearman-like Pearson correlation per deal
        c_p = cand_sc - cand_sc.mean(dim=1, keepdim=True)
        c_t = raw_effect - raw_effect.mean(dim=1, keepdim=True)
        denom = (c_p.norm(dim=1) * c_t.norm(dim=1)).clamp_min(1e-8)
        corr = (c_p * c_t).sum(dim=1) / denom
        return {
            "mean_u_rel": float(picked_u.mean().item()),
            "regret_vs_oracle": float(regret.mean().item()),
            "oracle_top1_acc": float((pred_best == ora_best).float().mean().item()),
            "oracle_top3_acc": float(ora_in_top3.item()),
            "cand_pearson_r": float(corr.mean().item()),
        }

    with torch.no_grad():
        with _autocast():
            v10_val_scores = pass_v10(val_h52_r2, val_g54_r2, val_hc13, val_pdir).float()
    v10_base_val = _eval_scores_on_dmc_set(v10_val_scores, val_cand_base, val_raw_base)
    print(
        f"[pass_v4] Baseline v10 pass.ihbn on val_base: "
        f"regret={v10_base_val['regret_vs_oracle'] * 100:.3f}pp | "
        f"u_rel={v10_base_val['mean_u_rel'] * 100:+.3f}pp | "
        f"top1={v10_base_val['oracle_top1_acc'] * 100:.1f}% | r={v10_base_val['cand_pearson_r']:.3f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Phase 1: Massive GPU Counterfactual DMC Rollouts + Online Teacher Training
    # ------------------------------------------------------------------
    print(
        f"\n=== Phase 1: GPU Counterfactual DMC Rollouts ({rollout_rounds} rounds x "
        f"P={pass_deals} x W={pass_worlds} x K={pass_candidates} = {rollout_rounds * rollout_pk:,} games) ===",
        flush=True,
    )
    teacher = PassSetTransformerV4(t_cfg).to(device)
    ema_teacher = copy.deepcopy(teacher).eval()
    for p in ema_teacher.parameters():
        p.requires_grad_(False)

    teacher_train_fwd = (
        _try_compile(_teacher_forward_tensors, fullgraph=False, dynamic=True, mode="default", name="teacher_train")
        if (compile_models and is_cuda)
        else _teacher_forward_tensors
    )

    total_est_steps = (rollout_rounds // max(1, online_update_every)) * online_steps_per_burst + consolidate_steps
    opt_teacher = torch.optim.AdamW(
        teacher.parameters(),
        lr=teacher_lr,
        weight_decay=1e-2,
        betas=(0.9, 0.98),
        fused=is_cuda,
    )

    # Preallocate GPU-resident replay buffer (<15 MB VRAM!)
    buf_cap = rollout_rounds * pass_deals
    buf_hc13 = torch.empty((buf_cap, 13), device=device, dtype=torch.int16)
    buf_dir = torch.empty((buf_cap,), device=device, dtype=torch.int8)
    buf_scores = torch.empty((buf_cap, 4), device=device, dtype=torch.int16)
    buf_cand = torch.empty((buf_cap, pass_candidates), device=device, dtype=torch.int16)
    buf_eff = torch.empty((buf_cap, pass_candidates), device=device, dtype=torch.float32)
    buf_raw = torch.empty((buf_cap, pass_candidates), device=device, dtype=torch.float32)
    buf_len = 0

    teacher_step = 0
    best_val_regret = 1e9
    best_teacher_state = copy.deepcopy(teacher.state_dict())

    def _set_cosine_lr(opt: torch.optim.Optimizer, step: int, total: int, lr_max: float, lr_min: float, warmup: int) -> float:
        if step < warmup:
            lr = lr_max * float(step + 1) / float(max(1, warmup))
        else:
            prog = min(1.0, float(step - warmup) / float(max(1, total - warmup)))
            lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr
        return lr

    def _update_ema(src: nn.Module, dst: nn.Module, decay: float = 0.992) -> None:
        with torch.no_grad():
            for ps, pd in zip(src.parameters(), dst.parameters()):
                pd.mul_(decay).add_(ps, alpha=1.0 - decay)

    def _teacher_train_step(batch_size: int) -> float:
        nonlocal teacher_step
        idx = torch.randint(0, buf_len, (batch_size,), device=device)
        hc13 = buf_hc13[idx].long()
        pdir = buf_dir[idx].long()
        sc_rel = buf_scores[idx].float()
        cand = buf_cand[idx].long()
        eff = buf_eff[idx]

        # 50% exact C<->D symmetry augmentation on (hand, cand_tri)
        sw_mask = torch.rand((batch_size,), device=device) < 0.5
        if bool(sw_mask.any()):
            sw_hc13, _, tri_perm = swap_cd_hand_and_triple_perm(hc13)
            sw_cand = tri_perm.gather(1, cand)
            hc13 = torch.where(sw_mask.unsqueeze(1), sw_hc13, hc13)
            cand = torch.where(sw_mask.unsqueeze(1), sw_cand, cand)

        kp24 = compute_kept_profile_24(hc13)
        _set_cosine_lr(opt_teacher, teacher_step, total_est_steps, teacher_lr, teacher_min_lr, warmup=40)
        teacher.train()
        opt_teacher.zero_grad(set_to_none=True)
        with _autocast():
            sc286, util286, _ = teacher_train_fwd(teacher, hc13, pdir, sc_rel, kp24)
            loss = pass_dmc_ranking_loss(
                sc286, cand, eff, pass_temp=0.075, pass_kl_coef=0.25,
                util_pred_286=util286, util_coef=1.0,
            )
        loss.backward()
        nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
        opt_teacher.step()
        teacher_step += 1
        _update_ema(teacher, ema_teacher, decay=0.992 if teacher_step > 60 else 0.95)
        return float(loss.item())

    @torch.no_grad()
    def _eval_teacher_on_val_base(model: PassSetTransformerV4) -> dict[str, float]:
        was_tr = model.training
        model.eval()
        with _autocast():
            t_sc = model(_make_teacher_inp(val_hc13, val_pdir, val_scores), kept_profile_24=val_kp24).scores.float()
        if was_tr:
            model.train()
        return _eval_scores_on_dmc_set(t_sc, val_cand_base, val_raw_base)

    t_roll0 = time.perf_counter()
    games_generated = 0
    shrink_acc = 0.0
    rounds_done = 0
    last_t_loss = 0.0

    for r in range(rollout_rounds):
        elapsed_roll_min = (time.perf_counter() - t_roll0) / 60.0
        if r >= 40 and elapsed_roll_min >= max_rollout_minutes:
            print(
                f"[pass_v4] reached rollout wall budget ({elapsed_roll_min:.2f} min >= {max_rollout_minutes:.2f} min) "
                f"at round {r}/{rollout_rounds}; moving to consolidation.",
                flush=True,
            )
            break

        pdir = torch.randint(0, 3, (pass_deals,), device=device, dtype=torch.long)
        pre_hands, pdir, mscores = deal_hands_gpu(
            pass_deals, device, rules_id=rules_id, target_score=target_score, pass_dir=pdir
        )
        _, _, hc13 = encode_pass_obs_gpu(
            pre_hands, 0, pdir, mscores, target_score=target_score, rules_id=rules_id
        )

        # Active exploration: use EMA teacher proposals after warmup (round >= 24)
        prop_model = ema_teacher if (r >= 24 and teacher_step >= 16) else None
        cand_tri = _select_diverse_candidates(pre_hands, pdir, mscores, hc13, prop_model, K=pass_candidates)

        # Opponent pass mix: after round 100 mix 30% EMA-Teacher self-play passes with 55% v10 + 15% human-meta
        opp_t = ema_teacher if (r >= 100 and teacher_step >= 100) else None
        opp_t_frac = 0.30 if opp_t is not None else 0.0

        eff_s, eff_r, m_shrink = _eval_candidates_crn(
            pre_hands, pdir, mscores, hc13, cand_tri,
            W=pass_worlds, opp_human_frac=human_frac, temp=play_temp,
            opp_teacher=opp_t, opp_teacher_frac=opp_t_frac,
            use_static_rollout_graph=True,
        )

        # Append to GPU replay buffer
        s0, s1 = buf_len, buf_len + pass_deals
        buf_hc13[s0:s1] = hc13.to(torch.int16)
        buf_dir[s0:s1] = pdir.to(torch.int8)
        buf_scores[s0:s1] = mscores.to(torch.int16)
        buf_cand[s0:s1] = cand_tri.to(torch.int16)
        buf_eff[s0:s1] = eff_s
        buf_raw[s0:s1] = eff_r
        buf_len = s1
        rounds_done += 1
        games_generated += rollout_pk
        shrink_acc += m_shrink

        if buf_len >= online_batch and ((r + 1) % online_update_every == 0):
            for _ in range(online_steps_per_burst):
                last_t_loss = _teacher_train_step(online_batch)

        if (r + 1) % 30 == 0 or r == 0:
            dt = max(1e-6, time.perf_counter() - t_roll0)
            gps = games_generated / dt
            val_m = _eval_teacher_on_val_base(ema_teacher) if teacher_step > 0 else {"regret_vs_oracle": 1.0, "mean_u_rel": 0.0, "oracle_top1_acc": 0.0}
            if teacher_step > 0 and val_m["regret_vs_oracle"] < best_val_regret:
                best_val_regret = val_m["regret_vs_oracle"]
                best_teacher_state = copy.deepcopy(ema_teacher.state_dict())
            print(
                f"[rollout {r + 1:3d}/{rollout_rounds}] deals={buf_len:,} games={games_generated:,} "
                f"({gps:,.0f} g/s) shrink={shrink_acc / rounds_done:.3f} t_step={teacher_step} "
                f"loss={last_t_loss:.4f} | val_regret={val_m['regret_vs_oracle'] * 100:.3f}pp "
                f"(v10={v10_base_val['regret_vs_oracle'] * 100:.3f}pp) top1={val_m['oracle_top1_acc'] * 100:.1f}%",
                flush=True,
            )

    t_roll_sec = time.perf_counter() - t_roll0
    rollout_games_per_sec = games_generated / max(1e-6, t_roll_sec)
    print(
        f"[pass_v4] Rollouts complete: {buf_len:,} unique deals, {games_generated:,} full games "
        f"in {t_roll_sec:.1f}s ({rollout_games_per_sec:,.0f} games/s)",
        flush=True,
    )

    # Consolidation training over full GPU-resident buffer
    print(f"\n=== Phase 1b: Teacher Consolidation ({consolidate_steps} steps @ B={consolidate_batch}) ===", flush=True)
    t_cons0 = time.perf_counter()
    # Adjust cosine LR horizon to exact remaining steps so LR always anneals cleanly to teacher_min_lr
    total_est_steps = teacher_step + consolidate_steps
    eff_cons_batch = min(consolidate_batch, buf_len)
    for cs in range(consolidate_steps):
        last_t_loss = _teacher_train_step(eff_cons_batch)
        if (cs + 1) % 75 == 0 or cs == consolidate_steps - 1:
            val_raw_m = _eval_teacher_on_val_base(teacher)
            val_ema_m = _eval_teacher_on_val_base(ema_teacher)
            for tag, mod, m in (("live", teacher, val_raw_m), ("ema", ema_teacher, val_ema_m)):
                if m["regret_vs_oracle"] < best_val_regret:
                    best_val_regret = m["regret_vs_oracle"]
                    best_teacher_state = copy.deepcopy(mod.state_dict())
            print(
                f"[consolidate {cs + 1:3d}/{consolidate_steps}] loss={last_t_loss:.4f} | "
                f"live_regret={val_raw_m['regret_vs_oracle'] * 100:.3f}pp "
                f"ema_regret={val_ema_m['regret_vs_oracle'] * 100:.3f}pp "
                f"(best={best_val_regret * 100:.3f}pp vs v10={v10_base_val['regret_vs_oracle'] * 100:.3f}pp)",
                flush=True,
            )

    t_cons_sec = time.perf_counter() - t_cons0
    teacher.load_state_dict(best_teacher_state)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)
    print(
        f"[pass_v4] Teacher consolidation done in {t_cons_sec:.1f}s | "
        f"selected best val_base regret={best_val_regret * 100:.3f}pp "
        f"(v10={v10_base_val['regret_vs_oracle'] * 100:.3f}pp)",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Phase 2: Teacher -> PassNetV4Student Compat Distillation + QAT Finish
    # ------------------------------------------------------------------
    print(
        f"\n=== Phase 2: Distilling Teacher -> PassNetV4Student Compat (748,088 B, "
        f"{distill_steps} steps x {2 * distill_pairs_per_step} hands = {distill_steps * 2 * distill_pairs_per_step:,} hands) ===",
        flush=True,
    )
    s_cfg = PassV4StudentConfig(
        bag_d=64,
        ctx_d=128,
        with_triple_res=False,
        bridge_teacher_dim=t_cfg.d_model,  # Training-only CAB bridge, discarded on .ihbn export!
    )
    student = PassNetV4Student(s_cfg).to(device)

    # Warm-start function-preservingly from shipped v10 pass.ihbn + initialize rules_id=3 row
    v3_warm = PassNetGPU(bag_d=64, ctx_d=128).to(device)
    v3_warm.load_from_ihbn(pass_raw)
    _initialize_rules_row(v3_warm.bag.weight, 52, v10_pass_rid, rules_id)
    student.warm_start_from_v3(v3_warm)
    del v3_warm

    # Verify warm-start parity on val set
    with torch.no_grad():
        ws_sc = student(val_h52_r3, val_g54_r3, val_hc13, val_pdir).float()
        ws_val = _eval_scores_on_dmc_set(ws_sc, val_cand_base, val_raw_base)
        ws_diff = float((ws_sc - v10_val_scores).abs().max().item())
        print(
            f"[pass_v4] Student warm-start parity: max_diff_vs_v10={ws_diff:.4f} | "
            f"val_regret={ws_val['regret_vs_oracle'] * 100:.3f}pp",
            flush=True,
        )

    distill_loss_fn = PassDistillationLossV4(
        PassDistillLossWeights(
            w_kl_full=1.0,
            w_kl_topk=0.75,
            w_l1_centered=0.25,
            w_bridge=0.10,
            temp=1.25,
            topk=16,
        )
    )
    opt_student = torch.optim.AdamW(
        student.parameters(),
        lr=distill_lr,
        weight_decay=1e-4,
        betas=(0.9, 0.99),
        fused=is_cuda,
    )

    teacher_infer_fwd = (
        _try_compile(_teacher_forward_tensors, fullgraph=False, dynamic=True, mode="default", name="teacher_distill_infer")
        if (compile_models and is_cuda)
        else _teacher_forward_tensors
    )

    qat_start_step = int(round(distill_steps * (1.0 - distill_qat_frac)))
    best_student_qat_regret = 1e9
    best_student_qat_state: dict[str, torch.Tensor] | None = None
    t_dist0 = time.perf_counter()

    # Pre-check teacher output on validation set for distillation fidelity tracking
    with torch.no_grad():
        with _autocast():
            teacher_val_scores = teacher(_make_teacher_inp(val_hc13, val_pdir, val_scores), kept_profile_24=val_kp24).scores.float()
        teacher_val_top1 = teacher_val_scores.argmax(dim=1)

    for ds in range(distill_steps):
        if ds == qat_start_step:
            student.qat = True
            print(f"[distill] Enabled Factorized Integer-TF32 QAT at step {ds}/{distill_steps}", flush=True)

        _set_cosine_lr(opt_student, ds, distill_steps, distill_lr, 1.5e-5, warmup=80)

        # 1) Generate B_half fresh deals + their exact C<->D mirrors -> 2 * B_half hands!
        f_dir = torch.randint(0, 3, (distill_pairs_per_step,), device=device, dtype=torch.long)
        f_hands, f_dir, f_scores = deal_hands_gpu(
            distill_pairs_per_step, device, rules_id=rules_id, target_score=target_score, pass_dir=f_dir
        )
        f_hands_sw = f_hands[:, :, tb.cd_card_perm]
        all_hands = torch.cat([f_hands, f_hands_sw], dim=0)
        all_dir = torch.cat([f_dir, f_dir], dim=0)
        all_scores = torch.cat([f_scores, f_scores], dim=0)

        s_h52, s_g54, s_hc13 = encode_pass_obs_gpu(
            all_hands, 0, all_dir, all_scores, target_score=target_score, rules_id=rules_id
        )
        s_kp24 = compute_kept_profile_24(s_hc13)

        with torch.no_grad():
            with _autocast():
                t_sc, _, t_ctx = teacher_infer_fwd(teacher, s_hc13, all_dir, all_scores, s_kp24)
            from pass_v4_transformer import PassModelOutput

            t_out = PassModelOutput(
                scores=t_sc,
                centered_scores=t_sc - t_sc.mean(dim=1, keepdim=True),
                util_pred=None,
                ctx_emb=t_ctx,
                card_emb=None,
            )

        # 2) Direct counterfactual DMC anchor minibatch from replay buffer (with 50% C<->D aug)
        b_sz = min(distill_buf_batch, buf_len)
        b_idx = torch.randint(0, buf_len, (b_sz,), device=device)
        b_hc13 = buf_hc13[b_idx].long()
        b_dir = buf_dir[b_idx].long()
        b_scores = buf_scores[b_idx].to(torch.int32)
        b_cand = buf_cand[b_idx].long()
        b_eff = buf_eff[b_idx]

        sw_m = torch.rand((b_sz,), device=device) < 0.5
        if bool(sw_m.any()):
            b_sw_hc13, _, b_tri_perm = swap_cd_hand_and_triple_perm(b_hc13)
            b_hc13 = torch.where(sw_m.unsqueeze(1), b_sw_hc13, b_hc13)
            b_cand = torch.where(sw_m.unsqueeze(1), b_tri_perm.gather(1, b_cand), b_cand)

        # Reconstruct pre_hands[:, 0, :] binary mask for encode_pass_obs_gpu (seats 1..3 unused for seat 0!)
        b_pre = torch.zeros((b_sz, 4, 52), device=device, dtype=torch.bool)
        b_pre[:, 0, :].scatter_(1, b_hc13, True)
        b_h52, b_g54, b_hc13_enc = encode_pass_obs_gpu(
            b_pre, 0, b_dir, b_scores, target_score=target_score, rules_id=rules_id
        )

        student.train()
        opt_student.zero_grad(set_to_none=True)
        with _autocast():
            s_out = student(s_h52, s_g54, s_hc13, all_dir, return_output=True)
            d_losses = distill_loss_fn(s_out, t_out)
            b_sc286 = student(b_h52, b_g54, b_hc13_enc, b_dir)
            dmc_anchor = pass_dmc_ranking_loss(b_sc286, b_cand, b_eff, pass_temp=0.075, pass_kl_coef=0.25)
            total_s_loss = d_losses["total"] + 0.15 * dmc_anchor

        total_s_loss.backward()
        nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt_student.step()

        if (ds + 1) % 250 == 0 or ds == distill_steps - 1:
            student.eval()
            with torch.no_grad():
                sv_sc = student(val_h52_r3, val_g54_r3, val_hc13, val_pdir).float()
                sv_m = _eval_scores_on_dmc_set(sv_sc, val_cand_base, val_raw_base)
                top1_agree = float((sv_sc.argmax(dim=1) == teacher_val_top1).float().mean().item())
                if student.qat and sv_m["regret_vs_oracle"] < best_student_qat_regret:
                    best_student_qat_regret = sv_m["regret_vs_oracle"]
                    best_student_qat_state = copy.deepcopy(student.state_dict())
            print(
                f"[distill {ds + 1:4d}/{distill_steps}] qat={int(student.qat)} "
                f"loss={float(total_s_loss.item()):.4f} (kl={float(d_losses['kl_full'].item()):.4f} "
                f"topk={float(d_losses['kl_topk'].item()):.4f} dmc={float(dmc_anchor.item()):.4f}) | "
                f"val_regret={sv_m['regret_vs_oracle'] * 100:.3f}pp (v10={v10_base_val['regret_vs_oracle'] * 100:.3f}pp) "
                f"t_agree={top1_agree * 100:.1f}%",
                flush=True,
            )

    t_dist_sec = time.perf_counter() - t_dist0
    if best_student_qat_state is not None:
        student.load_state_dict(best_student_qat_state)
    student.qat = True
    student.eval()

    # Export exact 748,088 B drop-in `.ihbn` & verify integer parity
    compat_bytes = student.export_ihbn_compat(rules_id=rules_id)
    assert len(compat_bytes) == 748_088, f"Expected exact 748,088 B ABI, got {len(compat_bytes)}"
    compat_crc = zlib.crc32(compat_bytes) & 0xFFFFFFFF
    parsed = ihbn_mod.read_ihbn(compat_bytes)
    assert parsed["model_kind"] == ihbn_mod.MODEL_KIND_PASS
    assert parsed["rules_id"] == rules_id
    assert len(parsed["descriptors"]) == 5

    student_frozen = frozen_ihbn(compat_bytes, device)
    with torch.no_grad():
        qat_sc = student(val_h52_r3, val_g54_r3, val_hc13, val_pdir).float()
        frz_sc = student_frozen(val_h52_r3, val_g54_r3, val_hc13, val_pdir).float()
        export_parity_err = float((qat_sc - frz_sc).abs().max().item())
        # Measure Student INT8 C<->D consistency on val set
        sw_val_hands = val_hands[:, :, tb.cd_card_perm]
        sw_h52, sw_g54, sw_hc13_v = encode_pass_obs_gpu(
            sw_val_hands, 0, val_pdir, val_scores, target_score=target_score, rules_id=rules_id
        )
        _, _, val_tri_perm = swap_cd_hand_and_triple_perm(val_hc13)
        frz_sw_sc = student_frozen(sw_h52, sw_g54, sw_hc13_v, val_pdir).float().gather(1, val_tri_perm)
        student_cd_top1_agree = float((frz_sw_sc.argmax(dim=1) == frz_sc.argmax(dim=1)).float().mean().item())
        # Same C<->D check for v10
        sw_h52_r2, sw_g54_r2, _ = encode_pass_obs_gpu(
            sw_val_hands, 0, val_pdir, val_scores, target_score=target_score, rules_id=v10_pass_rid
        )
        v10_sw_sc = pass_v10(sw_h52_r2, sw_g54_r2, sw_hc13_v, val_pdir).float().gather(1, val_tri_perm)
        v10_cd_top1_agree = float((v10_sw_sc.argmax(dim=1) == v10_val_scores.argmax(dim=1)).float().mean().item())

        # Full 286-triple Teacher -> Student INT8 distillation fidelity
        t_top1 = teacher_val_scores.argmax(dim=1)
        s_top1 = frz_sc.argmax(dim=1)
        distill_top1_agree = float((t_top1 == s_top1).float().mean().item())
        t_top3 = torch.topk(teacher_val_scores, k=3, dim=1).indices
        distill_s_in_t_top3 = float((t_top3 == s_top1.unsqueeze(1)).any(dim=1).float().mean().item())
        t_c = teacher_val_scores - teacher_val_scores.mean(dim=1, keepdim=True)
        s_c = frz_sc - frz_sc.mean(dim=1, keepdim=True)
        distill_pearson_r = float(((t_c * s_c).sum(dim=1) / (t_c.norm(dim=1) * s_c.norm(dim=1)).clamp_min(1e-8)).mean().item())

    print(
        f"[pass_v4] Exported pass_v12_compat.ihbn: {len(compat_bytes):,} B | crc32=0x{compat_crc:08x} | "
        f"QAT-vs-IHBN max_err={export_parity_err:.3e} | distill_sec={t_dist_sec:.1f}s\n"
        f"[pass_v4] Distillation fidelity (286 triples): top1_agree={distill_top1_agree * 100:.1f}% | "
        f"s_top1_in_t_top3={distill_s_in_t_top3 * 100:.1f}% | pearson_r={distill_pearson_r:.4f} | "
        f"C<->D top1 symmetry: student={student_cd_top1_agree * 100:.1f}% vs v10={v10_cd_top1_agree * 100:.1f}%",
        flush=True,
    )

    # Save artifacts to `/vol/v12`
    os.makedirs(out_dir, exist_ok=True)
    ihbn_out_path = Path(out_dir) / "pass_v12_compat.ihbn"
    teacher_ckpt_path = Path(out_dir) / "pass_v4_teacher.pt"
    ihbn_out_path.write_bytes(compat_bytes)
    torch.save(
        {
            "teacher_cfg": t_cfg.__dict__,
            "teacher_state_dict": {k: v.detach().cpu() for k, v in teacher.state_dict().items()},
            "student_cfg": s_cfg.__dict__,
            "student_state_dict": {k: v.detach().cpu() for k, v in student.state_dict().items()},
            "rules_id": rules_id,
            "target_score": target_score,
            "compat_crc32": f"0x{compat_crc:08x}",
        },
        teacher_ckpt_path,
    )

    # ------------------------------------------------------------------
    # Phase 3: Final Unbiased Held-Out Gold-Standard Evaluations
    # ------------------------------------------------------------------
    print("\n=== Phase 3a: Strictly Unseen Test Set Union-K DMC Regret Eval ===", flush=True)
    eval_gen = torch.Generator(device=device).manual_seed(seed + 888888)
    test_pdir = torch.randint(0, 3, (val_deals,), device=device, generator=eval_gen, dtype=torch.long)
    test_hands, test_pdir, test_scores = deal_hands_gpu(
        val_deals, device, rules_id=rules_id, target_score=target_score, pass_dir=test_pdir, generator=eval_gen
    )
    test_h52_r3, test_g54_r3, test_hc13 = encode_pass_obs_gpu(
        test_hands, 0, test_pdir, test_scores, target_score=target_score, rules_id=rules_id
    )
    test_h52_r2, test_g54_r2, _ = encode_pass_obs_gpu(
        test_hands, 0, test_pdir, test_scores, target_score=target_score, rules_id=v10_pass_rid
    )
    test_kp24 = compute_kept_profile_24(test_hc13)
    with torch.no_grad():
        with _autocast():
            test_v10_sc = pass_v10(test_h52_r2, test_g54_r2, test_hc13, test_pdir).float()
            test_tea_sc = teacher(_make_teacher_inp(test_hc13, test_pdir, test_scores), kept_profile_24=test_kp24).scores.float()
            test_stu_sc = student_frozen(test_h52_r3, test_g54_r3, test_hc13, test_pdir).float()

    # Build union K=16 candidate set on unseen test deals: top-4 v10 + top-4 Teacher + top-4 Student + random
    u_prio = torch.rand((val_deals, 286), device=device, generator=eval_gen)
    u_prio.scatter_(1, torch.topk(test_v10_sc, k=4, dim=1).indices, 30.0)
    u_prio.scatter_(1, torch.topk(test_stu_sc, k=4, dim=1).indices, 60.0)
    u_prio.scatter_(1, torch.topk(test_tea_sc, k=4, dim=1).indices, 90.0)
    test_cand_union = torch.topk(u_prio, k=pass_candidates, dim=1).indices

    u_raw_chunks = []
    for s0 in range(0, val_deals, 128):
        s1 = min(val_deals, s0 + 128)
        _, ef_r, _ = _eval_candidates_crn(
            test_hands[s0:s1], test_pdir[s0:s1], test_scores[s0:s1], test_hc13[s0:s1], test_cand_union[s0:s1],
            W=val_worlds, opp_human_frac=human_frac, temp=0.25,
            use_static_rollout_graph=False, rng_gen=eval_gen,
        )
        u_raw_chunks.append(ef_r)
    test_raw_union = torch.cat(u_raw_chunks, dim=0)

    dmc_v10 = _eval_scores_on_dmc_set(test_v10_sc, test_cand_union, test_raw_union)
    dmc_teacher = _eval_scores_on_dmc_set(test_tea_sc, test_cand_union, test_raw_union)
    dmc_student = _eval_scores_on_dmc_set(test_stu_sc, test_cand_union, test_raw_union)

    def _paired_dmc_gain(cand_scores: torch.Tensor, base_scores: torch.Tensor) -> dict[str, float]:
        c_pick = cand_scores.gather(1, test_cand_union).argmax(dim=1)
        b_pick = base_scores.gather(1, test_cand_union).argmax(dim=1)
        u_c = test_raw_union.gather(1, c_pick.unsqueeze(1)).squeeze(1)
        u_b = test_raw_union.gather(1, b_pick.unsqueeze(1)).squeeze(1)
        diff = u_c - u_b
        mean = float(diff.mean().item())
        se = float(diff.std(unbiased=True).item() / math.sqrt(len(diff)))
        t_stat = mean / max(1e-9, se)
        disagree = (c_pick != b_pick).float().mean().item()
        return {"delta_u": mean, "se": se, "t_stat": t_stat, "disagree_rate": float(disagree)}

    dmc_gain_teacher = _paired_dmc_gain(test_tea_sc, test_v10_sc)
    dmc_gain_student = _paired_dmc_gain(test_stu_sc, test_v10_sc)

    print(
        f"[DMC Union-16 Eval ({val_deals} deals x W={val_worlds})]\n"
        f"  v10 pass.ihbn (d8ba5ee5) : regret={dmc_v10['regret_vs_oracle'] * 100:.3f}pp | "
        f"u_rel={dmc_v10['mean_u_rel'] * 100:+.3f}pp | top1={dmc_v10['oracle_top1_acc'] * 100:.1f}% | r={dmc_v10['cand_pearson_r']:.3f}\n"
        f"  PassSetTransformerV4     : regret={dmc_teacher['regret_vs_oracle'] * 100:.3f}pp | "
        f"u_rel={dmc_teacher['mean_u_rel'] * 100:+.3f}pp | top1={dmc_teacher['oracle_top1_acc'] * 100:.1f}% | r={dmc_teacher['cand_pearson_r']:.3f} | "
        f"dU vs v10 = {dmc_gain_teacher['delta_u'] * 100:+.3f} ± {dmc_gain_teacher['se'] * 100:.3f}pp (t={dmc_gain_teacher['t_stat']:+.2f})\n"
        f"  pass_v12_compat (INT8)   : regret={dmc_student['regret_vs_oracle'] * 100:.3f}pp | "
        f"u_rel={dmc_student['mean_u_rel'] * 100:+.3f}pp | top1={dmc_student['oracle_top1_acc'] * 100:.1f}% | r={dmc_student['cand_pearson_r']:.3f} | "
        f"dU vs v10 = {dmc_gain_student['delta_u'] * 100:+.3f} ± {dmc_gain_student['se'] * 100:.3f}pp (t={dmc_gain_student['t_stat']:+.2f})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Phase 3b: Direct Full-286 Duplicate Match-Play Eval vs v10 pass.ihbn
    # ------------------------------------------------------------------
    print(f"\n=== Phase 3b: Full-286 Duplicate Match-Play Eval ({h2h_deals:,} unseen deals) ===", flush=True)

    @torch.no_grad()
    def _run_duplicate_h2h(
        *,
        n_deals: int,
        human_table: bool,
        play_eval_temp: float,
        rng_seed: int,
    ) -> dict[str, dict[str, float]]:
        gen = torch.Generator(device=device).manual_seed(rng_seed)
        h_dir = torch.randint(0, 3, (n_deals,), device=device, generator=gen, dtype=torch.long)
        h_hands, h_dir, h_scores = deal_hands_gpu(
            n_deals, device, rules_id=rules_id, target_score=target_score, pass_dir=h_dir, generator=gen
        )

        # Opponents (seats 1, 2, 3) identical across all 3 arms!
        if human_table:
            opp_p = human_meta_pass_gpu(h_hands)
        else:
            opp_p = _choose_passes_v10(h_hands, h_dir, h_scores, explore_eps=0.0, seats=(1, 2, 3))

        # Seat 0 free 286-triple argmax for each arm
        h52_r3, g54_r3, hc13 = encode_pass_obs_gpu(
            h_hands, 0, h_dir, h_scores, target_score=target_score, rules_id=rules_id
        )
        h52_r2, g54_r2, _ = encode_pass_obs_gpu(
            h_hands, 0, h_dir, h_scores, target_score=target_score, rules_id=v10_pass_rid
        )
        kp24 = compute_kept_profile_24(hc13)
        with _autocast():
            sc_v10 = pass_v10(h52_r2, g54_r2, hc13, h_dir).float()
            sc_tea = teacher(_make_teacher_inp(hc13, h_dir, h_scores), kept_profile_24=kp24).scores.float()
            sc_stu = student_frozen(h52_r3, g54_r3, hc13, h_dir).float()

        tri_v10 = sc_v10.argmax(dim=1)
        tri_tea = sc_tea.argmax(dim=1)
        tri_stu = sc_stu.argmax(dim=1)

        # Stack all 3 arms together [3 * N] so CRN play noise is IDENTICAL across arms!
        arms_tri = torch.stack([tri_v10, tri_tea, tri_stu], dim=1)  # [N, 3]
        K_arm = 3
        exp_hands = h_hands.repeat_interleave(K_arm, dim=0)
        exp_dir = h_dir.repeat_interleave(K_arm, dim=0)
        exp_scores = h_scores.repeat_interleave(K_arm, dim=0)
        exp_passes = opp_p.repeat_interleave(K_arm, dim=0)
        hc13_exp = hc13.repeat_interleave(K_arm, dim=0)
        exp_passes[:, 0, :] = hc13_exp.gather(1, tb.triples[arms_tri.reshape(-1)])

        # Run in chunks of 4096 deals (= 12288 games) for steady VRAM
        u0_arms_list = []
        chunk_deals = 4096
        with cached_play_qat(play_v10):
            for c0 in range(0, n_deals, chunk_deals):
                c1 = min(n_deals, c0 + chunk_deals)
                cn = c1 - c0
                g0, g1 = c0 * K_arm, c1 * K_arm
                st = apply_passes_gpu(
                    exp_hands[g0:g1], exp_dir[g0:g1], exp_passes[g0:g1], exp_scores[g0:g1],
                    rules_id=rules_id, target_score=target_score,
                )
                for step in range(52):
                    legal = legal_mask_gpu(st)
                    if step == 0 or step >= 48:
                        act = legal.long().argmax(dim=1)
                    else:
                        d208, s106, tac24, _ = encode_play_obs_gpu(
                            st, legal_mask=legal,
                            tactical_dtype=amp_dtype if amp_dtype is not None else torch.float32,
                        )
                        with _autocast():
                            pol = play_eval_fn(play_v10, d208, s106, tac24)
                        if play_eval_temp > 1e-4:
                            u_r = torch.rand((cn, 1, 52), device=device, generator=gen).clamp_(1e-6, 1.0 - 1e-6)
                            gumbel = -torch.log(-torch.log(u_r))
                            logp = _masked_log_softmax(pol, legal, temp=play_eval_temp)
                            act = (logp.view(cn, K_arm, 52) + gumbel).view(cn * K_arm, 52).masked_fill(~legal, -1e9).argmax(dim=1)
                        else:
                            act = pol.float().masked_fill(~legal, -1e9).argmax(dim=1)
                        if human_table:
                            h_act = heuristic_play_gpu(st, legal, human_meta=True)
                            act = torch.where(st.current_actor == 0, act, h_act)
                    step_gpu(st, act, core=step_core_eval)
                u_end = util_table.u01_hand_outcome(
                    st.match_scores, st.hand_points, target_score=target_score, rules_id=rules_id
                )
                u0_arms_list.append(u_end[:, 0].view(cn, K_arm))

        u0_arms = torch.cat(u0_arms_list, dim=0)  # [N, 3] -> (v10, teacher, student)
        res = {}
        for name, col, tri_c in (("teacher", 1, tri_tea), ("student_compat", 2, tri_stu)):
            diff = u0_arms[:, col] - u0_arms[:, 0]
            mean = float(diff.mean().item())
            se = float(diff.std(unbiased=True).item() / math.sqrt(n_deals))
            disagree_m = tri_c != tri_v10
            dis_rate = float(disagree_m.float().mean().item())
            dis_gain = float(diff[disagree_m].mean().item()) if bool(disagree_m.any()) else 0.0
            res[name] = {
                "mean_u": float(u0_arms[:, col].mean().item()),
                "v10_mean_u": float(u0_arms[:, 0].mean().item()),
                "delta_u": mean,
                "se": se,
                "t_stat": mean / max(1e-9, se),
                "disagree_rate": dis_rate,
                "delta_u_on_disagree": dis_gain,
            }
        return res

    h2h_neural_crn = _run_duplicate_h2h(n_deals=h2h_deals, human_table=False, play_eval_temp=0.15, rng_seed=seed + 501)
    h2h_neural_greedy = _run_duplicate_h2h(n_deals=h2h_deals, human_table=False, play_eval_temp=0.0, rng_seed=seed + 502)
    h2h_human_crn = _run_duplicate_h2h(n_deals=h2h_deals, human_table=True, play_eval_temp=0.15, rng_seed=seed + 503)

    for label, block in (
        ("Neural Table (T=0.15 CRN)", h2h_neural_crn),
        ("Neural Table (Greedy T=0)", h2h_neural_greedy),
        ("Human-Meta Table (T=0.15)", h2h_human_crn),
    ):
        print(f"[{label} | {h2h_deals:,} duplicate deals]", flush=True)
        for arm in ("teacher", "student_compat"):
            m = block[arm]
            print(
                f"  {arm:15s} vs v10: dU = {m['delta_u'] * 100:+.3f} ± {m['se'] * 100:.3f}pp "
                f"(t={m['t_stat']:+.2f}) | disagree={m['disagree_rate'] * 100:.1f}% "
                f"(on_dis={m['delta_u_on_disagree'] * 100:+.3f}pp)",
                flush=True,
            )

    total_wall_sec = time.perf_counter() - t_start
    summary: dict[str, Any] = {
        "gpu": gpu_name,
        "peak_bf16_tflops": peak_bf16_tflops,
        "teacher_params": teacher_params,
        "total_wall_sec": total_wall_sec,
        "rollout_sec": t_roll_sec,
        "consolidate_sec": t_cons_sec,
        "distill_sec": t_dist_sec,
        "unique_deals_generated": buf_len,
        "total_games_generated": games_generated,
        "rollout_games_per_sec": rollout_games_per_sec,
        "bench_teacher": {
            "batch_size": bench_batch,
            "deals_per_sec": bench_deals_per_sec,
            "flops_per_deal_fwd_bwd": flops_per_deal_fwd_bwd,
            "tflops": bench_tflops,
            "mfu_pct": bench_mfu_pct,
            "peak_vram_gb": peak_vram_gb,
            "cd_equiv_fp32_max_err": cd_equiv_err,
        },
        "distillation": {
            "distill_hands_seen": distill_steps * 2 * distill_pairs_per_step,
            "compat_bytes_len": len(compat_bytes),
            "compat_crc32": f"0x{compat_crc:08x}",
            "v10_pass_crc32": f"0x{v10_pass_crc:08x}",
            "qat_vs_ihbn_max_err": export_parity_err,
            "top1_agree_with_teacher": distill_top1_agree,
            "student_top1_in_teacher_top3": distill_s_in_t_top3,
            "pearson_r_286": distill_pearson_r,
            "student_cd_top1_symmetry": student_cd_top1_agree,
            "v10_cd_top1_symmetry": v10_cd_top1_agree,
            "vol_ihbn_path": str(ihbn_out_path),
            "vol_teacher_ckpt": str(teacher_ckpt_path),
        },
        "eval_dmc_union16": {
            "val_deals": val_deals,
            "val_worlds": val_worlds,
            "v10": dmc_v10,
            "teacher": dmc_teacher,
            "student_compat": dmc_student,
            "teacher_vs_v10": dmc_gain_teacher,
            "student_vs_v10": dmc_gain_student,
        },
        "eval_duplicate_h2h": {
            "h2h_deals": h2h_deals,
            "neural_crn_t015": h2h_neural_crn,
            "neural_greedy_t0": h2h_neural_greedy,
            "human_meta_crn_t015": h2h_human_crn,
        },
    }
    (Path(out_dir) / "pass_v4_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[pass_v4] ALL DONE in {total_wall_sec:.1f}s ({total_wall_sec / 60.0:.2f} min)!", flush=True)
    return {"summary": summary, "compat_ihbn_bytes": compat_bytes}


def _run_distill_v4_8desc_pipeline(
    *,
    teacher_ckpt_path: str,
    compat_ihbn_path: str = "/vol/v12/pass_v12_compat.ihbn",
    human_play_path: str = "/vol/data/human_meta_play_v2.ihbn",
    device_str: str = "cuda",
    models_dir: str = "/app/models",
    core_dir: str = "/app/src/core",
    out_dir: str = "/vol/v12",
    out_filename: str = "pass_v12_v4_8desc.ihbn",
    rules_id: int = 3,
    target_score: int = 75,
    bag_d: int = 128,
    ctx_d: int = 192,
    triple_res_dim: int = 32,
    distill_steps: int = 4000,
    distill_pairs_per_step: int = 1024,  # x2 C<->D mirrors = 2048 hands/step
    distill_lr: float = 2.2e-3,
    distill_qat_frac: float = 0.35,
    val_deals: int = 1024,
    val_worlds: int = 8,
    pass_candidates: int = 16,
    h2h_deals: int = 8192,
    compile_models: bool = True,
    seed: int = 2026,
) -> dict[str, Any]:
    """Fast ~2-min H100 upgrade: distill pre-trained 3.70M PassSetTransformerV4 into 8-descriptor
    `PassNetV4Student` (`ARCH_ID_PASS_V4 = 0x0001_0013`, `128->192`, `kept_24->32->1`) with
    scale-calibrated sharp KL + top-16 KL + centered Smooth-L1 + CAB bridge + C<->D pairs + QAT,
    then run 4-way unseen head-to-head benchmarks against `v10`, `pass_v12_compat`, and Teacher.
    """
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    for p in ("/app/ml", str(Path(__file__).resolve().parent)):
        if Path(p).is_dir() and p not in sys.path:
            sys.path.insert(0, p)

    import obs as obs_mod
    from gpu_env import (
        _EnvTables,
        _step_core,
        apply_passes_gpu,
        deal_hands_gpu,
        encode_pass_obs_gpu,
        encode_play_obs_gpu,
        heuristic_play_gpu,
        human_meta_pass_gpu,
        legal_mask_gpu,
        sparse_for_rules_id,
        step_gpu,
    )
    from gpu_models import PassNetGPU, cached_play_qat, frozen_ihbn
    from gpu_utility import GPUUtilityTable
    from pass_v4_transformer import (
        ARCH_ID_PASS_V4,
        PassDistillationLossV4,
        PassDistillLossWeights,
        PassModelOutput,
        PassNetV4Student,
        PassSetTransformerV4,
        PassTeacherInputs,
        PassV4StudentConfig,
        PassV4TeacherConfig,
        compute_kept_profile_24,
        count_parameters,
        frozen_pass_v4_ihbn,
        read_ihbn_pass_v4,
        swap_cd_hand_and_triple_perm,
    )

    t_start = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device_str)
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        gpu_name = torch.cuda.get_device_name(0)
        print(f"[pass_v4_8desc] GPU={gpu_name} torch={torch.__version__}", flush=True)
    else:
        gpu_name = "cpu"

    amp_dtype = torch.bfloat16 if (is_cuda and torch.cuda.is_bf16_supported()) else None
    tb = _EnvTables.get(device)

    def _autocast():
        if amp_dtype is not None:
            return torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        return torch.no_grad() if not torch.is_grad_enabled() else torch.enable_grad()

    def _masked_log_softmax(logits: torch.Tensor, legal: torch.Tensor, temp: float) -> torch.Tensor:
        scaled = (logits.float() / max(1e-4, float(temp))).masked_fill(~legal, -1e9)
        return F.log_softmax(scaled, dim=1)

    def _set_cosine_lr(opt: torch.optim.Optimizer, step: int, total: int, lr_max: float, lr_min: float, warmup: int) -> None:
        if step < warmup:
            lr = lr_max * float(step + 1) / float(max(1, warmup))
        else:
            prog = min(1.0, float(step - warmup) / float(max(1, total - warmup)))
            lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr

    def _make_teacher_inp(hc13: torch.Tensor, pdir: torch.Tensor, scores_rel: torch.Tensor) -> PassTeacherInputs:
        B = hc13.shape[0]
        return PassTeacherInputs(
            hand_cards_13=hc13.long(),
            pass_dir=pdir.long(),
            scores_rel=scores_rel.float(),
            target_score=torch.full((B,), float(target_score), device=device, dtype=torch.float32),
            rules_id=torch.full((B,), int(rules_id), device=device, dtype=torch.long),
            allow_moon_minus_26=torch.full((B,), 0.0 if rules_id == 1 else 1.0, device=device, dtype=torch.float32),
            qs_breaks_hearts=torch.full((B,), 1.0 if rules_id == 3 else 0.0, device=device, dtype=torch.float32),
        )

    def _teacher_fwd_tensors(
        model: PassSetTransformerV4,
        hc13: torch.Tensor,
        pdir: torch.Tensor,
        scores_rel: torch.Tensor,
        kp24: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        out = model(_make_teacher_inp(hc13, pdir, scores_rel), kept_profile_24=kp24)
        return out.scores, out.ctx_emb

    # ------------------------------------------------------------------
    # 1. Load Pre-Trained Teacher + v10 Anchors + Compat 5-desc + hp_v2
    # ------------------------------------------------------------------
    util_table = GPUUtilityTable(core_dir=core_dir).to(device)
    play_raw = (Path(models_dir) / "play.ihbn").read_bytes()
    pass_raw = (Path(models_dir) / "pass.ihbn").read_bytes()
    v10_pass_crc = zlib.crc32(pass_raw) & 0xFFFFFFFF

    play_v10 = frozen_ihbn(play_raw, device)
    pass_v10 = frozen_ihbn(pass_raw, device)
    v10_pass_rid = int(pass_v10.ihbn_rules_id)

    ckpt = torch.load(teacher_ckpt_path, map_location="cpu", weights_only=False)
    t_cfg_dict = dict(ckpt["teacher_cfg"])
    t_cfg_dict["dropout"] = 0.0
    t_cfg = PassV4TeacherConfig(**t_cfg_dict)
    teacher = PassSetTransformerV4(t_cfg).to(device)
    teacher.load_state_dict(ckpt["teacher_state_dict"])
    teacher.eval().requires_grad_(False)
    print(
        f"[pass_v4_8desc] Loaded pre-trained Teacher from {teacher_ckpt_path} "
        f"({count_parameters(teacher):,} params, d_model={t_cfg.d_model})",
        flush=True,
    )

    compat_frozen = None
    compat_crc = 0
    if compat_ihbn_path and Path(compat_ihbn_path).is_file():
        compat_raw = Path(compat_ihbn_path).read_bytes()
        compat_crc = zlib.crc32(compat_raw) & 0xFFFFFFFF
        compat_frozen = frozen_ihbn(compat_raw, device)
        print(
            f"[pass_v4_8desc] Loaded 5-desc compat baseline: {compat_ihbn_path} "
            f"({len(compat_raw):,} B, crc32=0x{compat_crc:08x}, rid={compat_frozen.ihbn_rules_id})",
            flush=True,
        )
    else:
        print(f"[pass_v4_8desc] Warning: compat baseline not found at {compat_ihbn_path}", flush=True)

    hp_v2_play = None
    if human_play_path and Path(human_play_path).is_file():
        hp_raw = Path(human_play_path).read_bytes()
        hp_v2_play = frozen_ihbn(hp_raw, device)
        print(
            f"[pass_v4_8desc] Loaded human_meta_play_v2: {human_play_path} "
            f"({len(hp_raw):,} B, rid={hp_v2_play.ihbn_rules_id})",
            flush=True,
        )
    else:
        print(f"[pass_v4_8desc] Note: human_meta_play_v2 not found at {human_play_path}; skipping hp_v2 table.", flush=True)

    def _play_policy(net, d208, s106, tac24):
        return net(d208, s106, tac24, policy_only=True)[0]

    if compile_models and is_cuda:
        teacher_infer_fwd = _try_compile(_teacher_fwd_tensors, fullgraph=False, dynamic=True, mode="default", name="t_infer_8d")
        play_eval_fn = _try_compile(_play_policy, fullgraph=True, dynamic=True, mode="default", name="play_eval_8d")
        step_core_eval = _try_compile(_step_core, fullgraph=True, dynamic=True, mode="default", name="step_eval_8d")
    else:
        teacher_infer_fwd = _teacher_fwd_tensors
        play_eval_fn = _play_policy
        step_core_eval = _step_core

    # ------------------------------------------------------------------
    # 2. Fixed Validation Deals (for distillation tracking & best QAT pick)
    # ------------------------------------------------------------------
    val_track_n = 2048 if is_cuda else 16
    val_gen = torch.Generator(device=device).manual_seed(seed + 424242)
    vt_dir = torch.randint(0, 3, (val_track_n,), device=device, generator=val_gen, dtype=torch.long)
    vt_hands, vt_dir, vt_scores = deal_hands_gpu(
        val_track_n, device, rules_id=rules_id, target_score=target_score, pass_dir=vt_dir, generator=val_gen
    )
    vt_h52, vt_g54, vt_hc13 = encode_pass_obs_gpu(
        vt_hands, 0, vt_dir, vt_scores, target_score=target_score, rules_id=rules_id
    )
    vt_kp24 = compute_kept_profile_24(vt_hc13)
    vt_hands_sw = vt_hands[:, :, tb.cd_card_perm]
    vt_h52_sw, vt_g54_sw, vt_hc13_sw = encode_pass_obs_gpu(
        vt_hands_sw, 0, vt_dir, vt_scores, target_score=target_score, rules_id=rules_id
    )
    vt_kp24_sw = compute_kept_profile_24(vt_hc13_sw)
    _, _, vt_tri_perm = swap_cd_hand_and_triple_perm(vt_hc13)

    with torch.no_grad():
        with _autocast():
            vt_t_sc, _ = teacher_infer_fwd(teacher, vt_hc13, vt_dir, vt_scores, vt_kp24)
        vt_t_sc = vt_t_sc.float()
        vt_t_c = vt_t_sc - vt_t_sc.mean(dim=1, keepdim=True)
        vt_t_top1 = vt_t_sc.argmax(dim=1)
        vt_t_top3 = torch.topk(vt_t_sc, k=3, dim=1).indices
        t_top2_vals = torch.topk(vt_t_sc, k=2, dim=1).values
        t_std = float(vt_t_c.std().item())
        t_margin12 = float((t_top2_vals[:, 0] - t_top2_vals[:, 1]).mean().item())
        print(
            f"[pass_v4_8desc] Teacher score scale on {val_track_n} unseen deals: "
            f"std={t_std:.4f} | mean(top1-top2)={t_margin12:.4f}",
            flush=True,
        )

    # ------------------------------------------------------------------
    # 3. Instantiate 8-Descriptor PassNetV4Student (128->192, kept_24->32->1)
    # ------------------------------------------------------------------
    s_cfg = PassV4StudentConfig(
        bag_d=bag_d,
        ctx_d=ctx_d,
        triple_res_dim=triple_res_dim,
        with_triple_res=True,
        bridge_teacher_dim=t_cfg.d_model,
    )
    student = PassNetV4Student(s_cfg).to(device)
    v3_warm = PassNetGPU(bag_d=64, ctx_d=128).to(device)
    v3_warm.load_from_ihbn(pass_raw)
    if v10_pass_rid == 2 and rules_id == 3:
        row = 52 + obs_mod.GLOBAL_OFFSETS[50]
        with torch.no_grad():
            v3_warm.bag.weight[row].copy_(v3_warm.bag.weight[row + 2])
    student.warm_start_from_v3(v3_warm)
    del v3_warm
    # Break exact zero-weight symmetry on triple_out so triple_ctx & triple_kept learn from step 0
    assert student.triple_out is not None
    with torch.no_grad():
        student.triple_out.weight.normal_(0.0, 1e-3)
        student.triple_out.bias.zero_()

    print(
        f"[pass_v4_8desc] PassNetV4Student(bag={bag_d}, ctx={ctx_d}, R={triple_res_dim}) "
        f"total_params={count_parameters(student):,} | ihbn_bytes={student.ihbn_size_bytes():,}",
        flush=True,
    )

    # Calibrated sharp distillation loss matching Teacher's native ~0.35 logit scale!
    distill_loss_fn = PassDistillationLossV4(
        PassDistillLossWeights(
            w_kl_full=6.0,
            w_kl_topk=18.0,
            w_l1_centered=2.5,
            w_bridge=0.20,
            temp=0.30,
            topk=16,
            topk_temp=0.12,
            l1_beta=0.05,
        )
    )
    opt_student = torch.optim.AdamW(
        student.parameters(),
        lr=distill_lr,
        weight_decay=1e-4,
        betas=(0.9, 0.99),
        fused=is_cuda,
    )

    @torch.no_grad()
    def _eval_fidelity(mod: nn.Module) -> dict[str, float]:
        was_tr = mod.training
        mod.eval()
        sc = mod(vt_h52, vt_g54, vt_hc13, vt_dir, kept_profile_24=vt_kp24).float()
        sc_sw = mod(vt_h52_sw, vt_g54_sw, vt_hc13_sw, vt_dir, kept_profile_24=vt_kp24_sw).float().gather(1, vt_tri_perm)
        if was_tr:
            mod.train()
        s_top1 = sc.argmax(dim=1)
        top1_agree = float((s_top1 == vt_t_top1).float().mean().item())
        s_in_t3 = float((vt_t_top3 == s_top1.unsqueeze(1)).any(dim=1).float().mean().item())
        s_c = sc - sc.mean(dim=1, keepdim=True)
        r286 = float(((vt_t_c * s_c).sum(dim=1) / (vt_t_c.norm(dim=1) * s_c.norm(dim=1)).clamp_min(1e-8)).mean().item())
        cd_sym = float((sc_sw.argmax(dim=1) == s_top1).float().mean().item())
        # Teacher-utility regret on full 286 triples (in Teacher logit units)
        t_best_sc = vt_t_sc.gather(1, vt_t_top1.unsqueeze(1)).squeeze(1)
        t_of_s_sc = vt_t_sc.gather(1, s_top1.unsqueeze(1)).squeeze(1)
        t_logit_gap = float((t_best_sc - t_of_s_sc).mean().item())
        return {
            "top1_agree": top1_agree,
            "s_top1_in_t_top3": s_in_t3,
            "pearson_r_286": r286,
            "cd_top1_sym": cd_sym,
            "teacher_logit_gap": t_logit_gap,
        }

    # ------------------------------------------------------------------
    # 4. Massive Fresh C<->D-Paired Online Distillation + QAT Finish
    # ------------------------------------------------------------------
    qat_start = int(round(distill_steps * (1.0 - distill_qat_frac)))
    best_qat_score = -1e9
    best_qat_state: dict[str, torch.Tensor] | None = None
    t_dist0 = time.perf_counter()

    print(
        f"\n=== Distilling 8-Desc PassNetV4Student ({distill_steps} steps x {2 * distill_pairs_per_step} hands = "
        f"{distill_steps * 2 * distill_pairs_per_step:,} C<->D-paired hands, QAT @ step {qat_start}) ===",
        flush=True,
    )
    for ds in range(distill_steps):
        if ds == qat_start:
            student.qat = True
            print(f"[v4_8desc] Enabled Factorized Integer-TF32 QAT at step {ds}/{distill_steps}", flush=True)

        _set_cosine_lr(opt_student, ds, distill_steps, distill_lr, 2e-5, warmup=120)

        f_dir = torch.randint(0, 3, (distill_pairs_per_step,), device=device, dtype=torch.long)
        f_hands, f_dir, f_scores = deal_hands_gpu(
            distill_pairs_per_step, device, rules_id=rules_id, target_score=target_score, pass_dir=f_dir
        )
        f_hands_sw = f_hands[:, :, tb.cd_card_perm]
        all_hands = torch.cat([f_hands, f_hands_sw], dim=0)
        all_dir = torch.cat([f_dir, f_dir], dim=0)
        all_scores = torch.cat([f_scores, f_scores], dim=0)

        s_h52, s_g54, s_hc13 = encode_pass_obs_gpu(
            all_hands, 0, all_dir, all_scores, target_score=target_score, rules_id=rules_id
        )
        s_kp24 = compute_kept_profile_24(s_hc13)

        with torch.no_grad():
            with _autocast():
                t_sc, t_ctx = teacher_infer_fwd(teacher, s_hc13, all_dir, all_scores, s_kp24)
            t_out = PassModelOutput(
                scores=t_sc,
                centered_scores=t_sc - t_sc.mean(dim=1, keepdim=True),
                util_pred=None,
                ctx_emb=t_ctx,
                card_emb=None,
            )

        student.train()
        opt_student.zero_grad(set_to_none=True)
        with _autocast():
            s_out = student(s_h52, s_g54, s_hc13, all_dir, kept_profile_24=s_kp24, return_output=True)
            losses = distill_loss_fn(s_out, t_out)
            loss = losses["total"]

        loss.backward()
        nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt_student.step()

        if (ds + 1) % 400 == 0 or ds == distill_steps - 1:
            fid = _eval_fidelity(student)
            if student.qat:
                # Prefer lowest teacher_logit_gap + highest r & top1_agree
                score_key = fid["pearson_r_286"] + 0.5 * fid["top1_agree"] - 2.0 * fid["teacher_logit_gap"]
                if score_key > best_qat_score:
                    best_qat_score = score_key
                    best_qat_state = copy.deepcopy(student.state_dict())
            print(
                f"[v4_8desc {ds + 1:4d}/{distill_steps}] qat={int(student.qat)} loss={float(loss.item()):.4f} "
                f"(kl={float(losses['kl_full'].item()):.4f} topk={float(losses['kl_topk'].item()):.4f} "
                f"l1={float(losses['l1_centered'].item()):.4f}) | "
                f"r={fid['pearson_r_286']:.4f} top1={fid['top1_agree'] * 100:.1f}% "
                f"in_top3={fid['s_top1_in_t_top3'] * 100:.1f}% cd_sym={fid['cd_top1_sym'] * 100:.1f}% "
                f"t_gap={fid['teacher_logit_gap']:.4f}",
                flush=True,
            )

    t_dist_sec = time.perf_counter() - t_dist0
    if best_qat_state is not None:
        student.load_state_dict(best_qat_state)
    student.qat = True
    student.eval()

    # ------------------------------------------------------------------
    # 5. Export & Strictly Verify 8-Descriptor ARCH_ID_PASS_V4 `.ihbn`
    # ------------------------------------------------------------------
    v4_bytes = student.export_ihbn_v4(rules_id=rules_id)
    v4_crc = zlib.crc32(v4_bytes) & 0xFFFFFFFF
    parsed_v4 = read_ihbn_pass_v4(v4_bytes)
    assert parsed_v4["model_kind"] == 3
    assert parsed_v4["arch_id"] == ARCH_ID_PASS_V4
    assert parsed_v4["rules_id"] == rules_id
    assert len(parsed_v4["descriptors"]) == 8

    v4_frozen = frozen_pass_v4_ihbn(v4_bytes, device)
    with torch.no_grad():
        qat_sc = student(vt_h52, vt_g54, vt_hc13, vt_dir, kept_profile_24=vt_kp24).float()
        frz_v4_sc = v4_frozen(vt_h52, vt_g54, vt_hc13, vt_dir, kept_profile_24=vt_kp24).float()
        v4_export_err = float((qat_sc - frz_v4_sc).abs().max().item())

    fid_v4_ihbn = _eval_fidelity(v4_frozen)

    # Also compute exact fidelity of compat 5-desc on the exact same 2,048-deal validation set!
    fid_compat_ihbn = None
    if compat_frozen is not None:
        with torch.no_grad():
            c_sc = compat_frozen(vt_h52, vt_g54, vt_hc13, vt_dir).float()
            c_sw = compat_frozen(vt_h52_sw, vt_g54_sw, vt_hc13_sw, vt_dir).float().gather(1, vt_tri_perm)
            c_top1 = c_sc.argmax(dim=1)
            c_c = c_sc - c_sc.mean(dim=1, keepdim=True)
            t_best_sc = vt_t_sc.gather(1, vt_t_top1.unsqueeze(1)).squeeze(1)
            fid_compat_ihbn = {
                "top1_agree": float((c_top1 == vt_t_top1).float().mean().item()),
                "s_top1_in_t_top3": float((vt_t_top3 == c_top1.unsqueeze(1)).any(dim=1).float().mean().item()),
                "pearson_r_286": float(((vt_t_c * c_c).sum(dim=1) / (vt_t_c.norm(dim=1) * c_c.norm(dim=1)).clamp_min(1e-8)).mean().item()),
                "cd_top1_sym": float((c_sw.argmax(dim=1) == c_top1).float().mean().item()),
                "teacher_logit_gap": float((t_best_sc - vt_t_sc.gather(1, c_top1.unsqueeze(1)).squeeze(1)).mean().item()),
            }

    print(
        f"\n[pass_v4_8desc] Exported {out_filename}: {len(v4_bytes):,} B | arch_id=0x{ARCH_ID_PASS_V4:08x} | "
        f"descs=8 | rules_id={rules_id} | crc32=0x{v4_crc:08x} | QAT-vs-IHBN max_err={v4_export_err:.3e} | "
        f"distill_sec={t_dist_sec:.1f}s\n"
        f"[pass_v4_8desc] Fidelity (286 triples, {val_track_n} unseen deals):\n"
        f"  v4_8desc (INT8) : r={fid_v4_ihbn['pearson_r_286']:.4f} | top1_agree={fid_v4_ihbn['top1_agree'] * 100:.1f}% | "
        f"in_top3={fid_v4_ihbn['s_top1_in_t_top3'] * 100:.1f}% | cd_sym={fid_v4_ihbn['cd_top1_sym'] * 100:.1f}% | "
        f"t_gap={fid_v4_ihbn['teacher_logit_gap']:.4f}",
        flush=True,
    )
    if fid_compat_ihbn is not None:
        print(
            f"  compat_5 (INT8) : r={fid_compat_ihbn['pearson_r_286']:.4f} | top1_agree={fid_compat_ihbn['top1_agree'] * 100:.1f}% | "
            f"in_top3={fid_compat_ihbn['s_top1_in_t_top3'] * 100:.1f}% | cd_sym={fid_compat_ihbn['cd_top1_sym'] * 100:.1f}% | "
            f"t_gap={fid_compat_ihbn['teacher_logit_gap']:.4f}",
            flush=True,
        )

    os.makedirs(out_dir, exist_ok=True)
    v4_vol_path = Path(out_dir) / out_filename
    v4_vol_path.write_bytes(v4_bytes)

    # ------------------------------------------------------------------
    # 6. Gold-Standard 4-Way Unseen Benchmarks (v10 vs compat_5 vs v4_8desc vs Teacher)
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _choose_passes_v10_det(pre_hands: torch.Tensor, pdir: torch.Tensor, mscores: torch.Tensor) -> torch.Tensor:
        B = pre_hands.shape[0]
        chosen = torch.zeros((B, 4, 3), device=device, dtype=torch.long)
        for s in (1, 2, 3):
            h52, g54, hc13 = encode_pass_obs_gpu(
                pre_hands, s, pdir, mscores, target_score=target_score, rules_id=v10_pass_rid
            )
            with _autocast():
                sc = pass_v10(h52, g54, hc13, pdir).float()
            chosen[:, s, :] = hc13.gather(1, tb.triples[sc.argmax(dim=1)])
        return chosen

    def _eval_scores_on_dmc(scores_286: torch.Tensor, cand_tri: torch.Tensor, raw_eff: torch.Tensor) -> dict[str, float]:
        cand_sc = scores_286.float().gather(1, cand_tri)
        pred_best = cand_sc.argmax(dim=1)
        ora_best = raw_eff.argmax(dim=1)
        picked_u = raw_eff.gather(1, pred_best.unsqueeze(1)).squeeze(1)
        ora_u = raw_eff.gather(1, ora_best.unsqueeze(1)).squeeze(1)
        top3_pred = torch.topk(cand_sc, k=3, dim=1).indices
        ora_in_top3 = (top3_pred == ora_best.unsqueeze(1)).any(dim=1).float().mean()
        cp = cand_sc - cand_sc.mean(dim=1, keepdim=True)
        ct = raw_eff - raw_eff.mean(dim=1, keepdim=True)
        r = ((cp * ct).sum(dim=1) / (cp.norm(dim=1) * ct.norm(dim=1)).clamp_min(1e-8)).mean()
        return {
            "mean_u_rel": float(picked_u.mean().item()),
            "regret_vs_oracle": float((ora_u - picked_u).mean().item()),
            "oracle_top1_acc": float((pred_best == ora_best).float().mean().item()),
            "oracle_top3_acc": float(ora_in_top3.item()),
            "cand_pearson_r": float(r.item()),
        }

    # 6a) 1,024-deal x W=8 Union-16 Counterfactual DMC Benchmark (exact seed + 888888)
    print(f"\n=== Benchmark A: Unseen Union-16 Counterfactual DMC ({val_deals} deals x W={val_worlds}) ===", flush=True)
    eval_gen = torch.Generator(device=device).manual_seed(seed + 888888)
    t_pdir = torch.randint(0, 3, (val_deals,), device=device, generator=eval_gen, dtype=torch.long)
    t_hands, t_pdir, t_scores = deal_hands_gpu(
        val_deals, device, rules_id=rules_id, target_score=target_score, pass_dir=t_pdir, generator=eval_gen
    )
    t_h52_r3, t_g54_r3, t_hc13 = encode_pass_obs_gpu(t_hands, 0, t_pdir, t_scores, target_score=target_score, rules_id=rules_id)
    t_h52_r2, t_g54_r2, _ = encode_pass_obs_gpu(t_hands, 0, t_pdir, t_scores, target_score=target_score, rules_id=v10_pass_rid)
    t_kp24 = compute_kept_profile_24(t_hc13)

    with torch.no_grad():
        with _autocast():
            sc_v10_t = pass_v10(t_h52_r2, t_g54_r2, t_hc13, t_pdir).float()
            sc_tea_t, _ = teacher_infer_fwd(teacher, t_hc13, t_pdir, t_scores, t_kp24)
            sc_tea_t = sc_tea_t.float()
            sc_v4_t = v4_frozen(t_h52_r3, t_g54_r3, t_hc13, t_pdir, kept_profile_24=t_kp24).float()
            sc_cmp_t = compat_frozen(t_h52_r3, t_g54_r3, t_hc13, t_pdir).float() if compat_frozen is not None else sc_v10_t

    u_prio = torch.rand((val_deals, 286), device=device, generator=eval_gen)
    u_prio.scatter_(1, torch.topk(sc_v10_t, k=4, dim=1).indices, 20.0)
    u_prio.scatter_(1, torch.topk(sc_cmp_t, k=4, dim=1).indices, 40.0)
    u_prio.scatter_(1, torch.topk(sc_v4_t, k=4, dim=1).indices, 70.0)
    u_prio.scatter_(1, torch.topk(sc_tea_t, k=4, dim=1).indices, 100.0)
    cand_u16 = torch.topk(u_prio, k=pass_candidates, dim=1).indices

    raw_chunks = []
    with torch.no_grad(), cached_play_qat(play_v10):
        for s0 in range(0, val_deals, 128):
            s1 = min(val_deals, s0 + 128)
            P = s1 - s0
            W = val_worlds
            K = pass_candidates
            PK = P * W * K
            ph = t_hands[s0:s1]
            pd = t_pdir[s0:s1]
            ms = t_scores[s0:s1]
            hc = t_hc13[s0:s1]
            ct = cand_u16[s0:s1]

            keys = torch.rand((P, W, 52), device=device, generator=eval_gen).masked_fill(ph[:, None, 0], 2.0)
            hidden = keys.argsort(dim=2)[:, :, :39].reshape(P * W, 3, 13)
            wh = ph.repeat_interleave(W, dim=0)
            wh[:, 1:].zero_().scatter_(2, hidden, True)
            wd = pd.repeat_interleave(W)
            ws = ms.repeat_interleave(W, dim=0)

            opp_p = _choose_passes_v10_det(wh, wd, ws)
            h_start = (P - round(P * 0.15)) * W
            if h_start < P * W:
                opp_p[h_start:, 1:] = human_meta_pass_gpu(wh[h_start:])[:, 1:]

            eh = wh.repeat_interleave(K, dim=0)
            ed = wd.repeat_interleave(K, dim=0)
            es = ws.repeat_interleave(K, dim=0)
            ep = opp_p.repeat_interleave(K, dim=0)
            ep[:, 0, :] = hc.repeat_interleave(W * K, dim=0).gather(1, tb.triples[ct.repeat_interleave(W, dim=0).reshape(PK)])

            st = apply_passes_gpu(eh, ed, ep, es, rules_id=rules_id, target_score=target_score)
            h_sl = slice(h_start * K, PK)
            h_view = st.batch_view(h_sl) if h_start < P * W else None
            for step in range(52):
                legal = legal_mask_gpu(st)
                if step == 0 or step >= 48:
                    act = legal.long().argmax(dim=1)
                else:
                    d208, s106, tac24, _ = encode_play_obs_gpu(
                        st, legal_mask=legal, tactical_dtype=amp_dtype if amp_dtype is not None else torch.float32
                    )
                    with _autocast():
                        pol = play_eval_fn(play_v10, d208, s106, tac24)
                    u_r = torch.rand((P * W, 1, 52), device=device, generator=eval_gen).clamp_(1e-6, 1.0 - 1e-6)
                    gumbel = -torch.log(-torch.log(u_r))
                    logp = _masked_log_softmax(pol, legal, temp=0.25)
                    act = (logp.view(P * W, K, 52) + gumbel).view(PK, 52).masked_fill(~legal, -1e9).argmax(dim=1)
                    if h_view is not None:
                        h_view.step_idx = step
                        h_act = heuristic_play_gpu(h_view, legal[h_sl], human_meta=True)
                        act[h_sl] = torch.where(h_view.current_actor == 0, act[h_sl], h_act)
                step_gpu(st, act, core=step_core_eval)
            u_end = util_table.u01_hand_outcome(st.match_scores, st.hand_points, target_score=target_score, rules_id=rules_id)
            wu = u_end[:, 0].view(P, W, K)
            raw_chunks.append((wu - wu.mean(dim=2, keepdim=True)).mean(dim=1))

    raw_u16 = torch.cat(raw_chunks, dim=0)

    def _paired_u16(a_sc: torch.Tensor, b_sc: torch.Tensor) -> dict[str, float]:
        ap = a_sc.gather(1, cand_u16).argmax(dim=1)
        bp = b_sc.gather(1, cand_u16).argmax(dim=1)
        diff = raw_u16.gather(1, ap.unsqueeze(1)).squeeze(1) - raw_u16.gather(1, bp.unsqueeze(1)).squeeze(1)
        m = float(diff.mean().item())
        se = float(diff.std(unbiased=True).item() / math.sqrt(len(diff)))
        return {"delta_u": m, "se": se, "t_stat": m / max(1e-9, se), "disagree_rate": float((ap != bp).float().mean().item())}

    dmc_metrics = {
        "v10": _eval_scores_on_dmc(sc_v10_t, cand_u16, raw_u16),
        "compat_5desc": _eval_scores_on_dmc(sc_cmp_t, cand_u16, raw_u16),
        "v4_8desc": _eval_scores_on_dmc(sc_v4_t, cand_u16, raw_u16),
        "teacher": _eval_scores_on_dmc(sc_tea_t, cand_u16, raw_u16),
        "v4_8desc_vs_v10": _paired_u16(sc_v4_t, sc_v10_t),
        "v4_8desc_vs_compat": _paired_u16(sc_v4_t, sc_cmp_t),
        "v4_8desc_vs_teacher": _paired_u16(sc_v4_t, sc_tea_t),
        "compat_vs_v10": _paired_u16(sc_cmp_t, sc_v10_t),
        "teacher_vs_v10": _paired_u16(sc_tea_t, sc_v10_t),
    }
    for k_name in ("v10", "compat_5desc", "v4_8desc", "teacher"):
        m = dmc_metrics[k_name]
        print(
            f"  {k_name:14s}: regret={m['regret_vs_oracle'] * 100:.3f}pp | u_rel={m['mean_u_rel'] * 100:+.3f}pp | "
            f"top1={m['oracle_top1_acc'] * 100:.1f}% | top3={m['oracle_top3_acc'] * 100:.1f}% | r={m['cand_pearson_r']:.3f}",
            flush=True,
        )
    for pair_k in ("v4_8desc_vs_v10", "v4_8desc_vs_compat", "v4_8desc_vs_teacher", "compat_vs_v10", "teacher_vs_v10"):
        p_m = dmc_metrics[pair_k]
        print(
            f"  {pair_k:22s}: dU = {p_m['delta_u'] * 100:+.3f} ± {p_m['se'] * 100:.3f}pp "
            f"(t={p_m['t_stat']:+.2f}, dis={p_m['disagree_rate'] * 100:.1f}%)",
            flush=True,
        )

    # 6b) 4-Way Full-286 Duplicate Match-Play Eval (8,192 unseen deals per table!)
    print(f"\n=== Benchmark B: 4-Way Full-286 Duplicate Match-Play ({h2h_deals:,} unseen deals) ===", flush=True)

    @torch.no_grad()
    def _run_4way_h2h(
        *,
        n_deals: int,
        opp_mode: str,  # "neural" | "hp_v2" | "human_heur"
        play_eval_temp: float,
        rng_seed: int,
    ) -> dict[str, Any]:
        gen = torch.Generator(device=device).manual_seed(rng_seed)
        h_dir = torch.randint(0, 3, (n_deals,), device=device, generator=gen, dtype=torch.long)
        h_hands, h_dir, h_scores = deal_hands_gpu(
            n_deals, device, rules_id=rules_id, target_score=target_score, pass_dir=h_dir, generator=gen
        )
        if opp_mode == "neural":
            opp_p = _choose_passes_v10_det(h_hands, h_dir, h_scores)
        else:
            opp_p = human_meta_pass_gpu(h_hands)

        h52_r3, g54_r3, hc13 = encode_pass_obs_gpu(h_hands, 0, h_dir, h_scores, target_score=target_score, rules_id=rules_id)
        h52_r2, g54_r2, _ = encode_pass_obs_gpu(h_hands, 0, h_dir, h_scores, target_score=target_score, rules_id=v10_pass_rid)
        kp24 = compute_kept_profile_24(hc13)

        with _autocast():
            sc_v10 = pass_v10(h52_r2, g54_r2, hc13, h_dir).float()
            sc_cmp = compat_frozen(h52_r3, g54_r3, hc13, h_dir).float() if compat_frozen is not None else sc_v10
            sc_v4 = v4_frozen(h52_r3, g54_r3, hc13, h_dir, kept_profile_24=kp24).float()
            sc_tea, _ = teacher_infer_fwd(teacher, hc13, h_dir, h_scores, kp24)
            sc_tea = sc_tea.float()

        tris = [sc_v10.argmax(dim=1), sc_cmp.argmax(dim=1), sc_v4.argmax(dim=1), sc_tea.argmax(dim=1)]
        arms_tri = torch.stack(tris, dim=1)  # [N, 4] -> 0:v10, 1:compat, 2:v4_8desc, 3:teacher
        K_arm = 4
        exp_hands = h_hands.repeat_interleave(K_arm, dim=0)
        exp_dir = h_dir.repeat_interleave(K_arm, dim=0)
        exp_scores = h_scores.repeat_interleave(K_arm, dim=0)
        exp_passes = opp_p.repeat_interleave(K_arm, dim=0)
        hc13_exp = hc13.repeat_interleave(K_arm, dim=0)
        exp_passes[:, 0, :] = hc13_exp.gather(1, tb.triples[arms_tri.reshape(-1)])

        u0_list = []
        chunk_deals = 4096
        models_to_cache = [play_v10] + ([hp_v2_play] if (opp_mode == "hp_v2" and hp_v2_play is not None) else [])
        with cached_play_qat(*models_to_cache):
            for c0 in range(0, n_deals, chunk_deals):
                c1 = min(n_deals, c0 + chunk_deals)
                cn = c1 - c0
                g0, g1 = c0 * K_arm, c1 * K_arm
                st = apply_passes_gpu(
                    exp_hands[g0:g1], exp_dir[g0:g1], exp_passes[g0:g1], exp_scores[g0:g1],
                    rules_id=rules_id, target_score=target_score,
                )
                for step in range(52):
                    legal = legal_mask_gpu(st)
                    if step == 0 or step >= 48:
                        act = legal.long().argmax(dim=1)
                    else:
                        d208, s106, tac24, _ = encode_play_obs_gpu(
                            st, legal_mask=legal,
                            tactical_dtype=amp_dtype if amp_dtype is not None else torch.float32,
                        )
                        with _autocast():
                            pol = play_eval_fn(play_v10, d208, s106, tac24)
                        if opp_mode == "hp_v2" and hp_v2_play is not None:
                            s106_hp = sparse_for_rules_id(s106, hp_v2_play.ihbn_rules_id, st.rules_id)
                            with _autocast():
                                pol_hp = play_eval_fn(hp_v2_play, d208, s106_hp, tac24)
                            pol = torch.where((st.current_actor == 0).unsqueeze(1), pol, pol_hp)
                        if play_eval_temp > 1e-4:
                            u_r = torch.rand((cn, 1, 52), device=device, generator=gen).clamp_(1e-6, 1.0 - 1e-6)
                            gumbel = -torch.log(-torch.log(u_r))
                            logp = _masked_log_softmax(pol, legal, temp=play_eval_temp)
                            act = (logp.view(cn, K_arm, 52) + gumbel).view(cn * K_arm, 52).masked_fill(~legal, -1e9).argmax(dim=1)
                        else:
                            act = pol.float().masked_fill(~legal, -1e9).argmax(dim=1)
                        if opp_mode == "human_heur":
                            h_act = heuristic_play_gpu(st, legal, human_meta=True)
                            act = torch.where(st.current_actor == 0, act, h_act)
                    step_gpu(st, act, core=step_core_eval)
                u_end = util_table.u01_hand_outcome(
                    st.match_scores, st.hand_points, target_score=target_score, rules_id=rules_id
                )
                u0_list.append(u_end[:, 0].view(cn, K_arm))

        u0 = torch.cat(u0_list, dim=0)  # [N, 4]
        names = ("v10", "compat_5desc", "v4_8desc", "teacher")

        def _cmp(i_a: int, i_b: int) -> dict[str, float]:
            diff = u0[:, i_a] - u0[:, i_b]
            m = float(diff.mean().item())
            se = float(diff.std(unbiased=True).item() / math.sqrt(n_deals))
            dis_m = tris[i_a] != tris[i_b]
            return {
                "mean_u_a": float(u0[:, i_a].mean().item()),
                "mean_u_b": float(u0[:, i_b].mean().item()),
                "delta_u": m,
                "se": se,
                "t_stat": m / max(1e-9, se),
                "disagree_rate": float(dis_m.float().mean().item()),
                "delta_u_on_disagree": float(diff[dis_m].mean().item()) if bool(dis_m.any()) else 0.0,
            }

        return {
            "mean_u": {names[i]: float(u0[:, i].mean().item()) for i in range(4)},
            "compat_vs_v10": _cmp(1, 0),
            "v4_8desc_vs_v10": _cmp(2, 0),
            "teacher_vs_v10": _cmp(3, 0),
            "v4_8desc_vs_compat": _cmp(2, 1),
            "v4_8desc_vs_teacher": _cmp(2, 3),
        }

    h2h_results: dict[str, Any] = {}
    table_specs = [
        ("neural_crn_t015", "Neural Table (v10 play, T=0.15 CRN)", "neural", 0.15, seed + 501),
        ("neural_greedy_t0", "Neural Table (v10 play, Greedy T=0)", "neural", 0.0, seed + 502),
    ]
    if hp_v2_play is not None:
        table_specs.append(("human_hp_v2_t015", "Human-Meta Table (hp_v2 play + human pass, T=0.15)", "hp_v2", 0.15, seed + 503))
    table_specs.append(("human_heur_t015", "Human-Meta Heuristic Table (heur play + human pass, T=0.15)", "human_heur", 0.15, seed + 504))

    for key, label, mode, temp_v, rseed in table_specs:
        res_t = _run_4way_h2h(n_deals=h2h_deals, opp_mode=mode, play_eval_temp=temp_v, rng_seed=rseed)
        h2h_results[key] = res_t
        print(f"[{label} | {h2h_deals:,} duplicate deals]", flush=True)
        for ck in ("compat_vs_v10", "v4_8desc_vs_v10", "teacher_vs_v10", "v4_8desc_vs_compat", "v4_8desc_vs_teacher"):
            m = res_t[ck]
            print(
                f"  {ck:21s}: dU = {m['delta_u'] * 100:+.3f} ± {m['se'] * 100:.3f}pp "
                f"(t={m['t_stat']:+.2f}) | dis={m['disagree_rate'] * 100:.1f}% "
                f"(on_dis={m['delta_u_on_disagree'] * 100:+.3f}pp)",
                flush=True,
            )

    total_wall_sec = time.perf_counter() - t_start
    summary: dict[str, Any] = {
        "mode": "distill_v4_8desc",
        "gpu": gpu_name,
        "total_wall_sec": total_wall_sec,
        "distill_sec": t_dist_sec,
        "teacher_ckpt": teacher_ckpt_path,
        "v10_pass_crc32": f"0x{v10_pass_crc:08x}",
        "compat_crc32": f"0x{compat_crc:08x}" if compat_frozen is not None else None,
        "v4_8desc_arch_id": f"0x{ARCH_ID_PASS_V4:08x}",
        "v4_8desc_bytes": len(v4_bytes),
        "v4_8desc_crc32": f"0x{v4_crc:08x}",
        "v4_8desc_vol_path": str(v4_vol_path),
        "v4_8desc_desc_shapes": [(d["op"], d["rows"], d["cols"]) for d in parsed_v4["descriptors"]],
        "qat_vs_ihbn_max_err": v4_export_err,
        "distill_hands_seen": distill_steps * 2 * distill_pairs_per_step,
        "teacher_score_std": t_std,
        "teacher_margin12": t_margin12,
        "fidelity_v4_8desc": fid_v4_ihbn,
        "fidelity_compat_5desc": fid_compat_ihbn,
        "eval_dmc_union16": dmc_metrics,
        "eval_duplicate_h2h": h2h_results,
    }
    (Path(out_dir) / "pass_v4_8desc_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[pass_v4_8desc] ALL DONE in {total_wall_sec:.1f}s ({total_wall_sec / 60.0:.2f} min)!", flush=True)
    return {"summary": summary, "v4_8desc_ihbn_bytes": v4_bytes}


@app.function(
    image=image,
    gpu="H100",
    timeout=1800,
    volumes={"/vol": vol},
)
def train_and_distill_pass_v4_h100(
    rollout_rounds: int = 400,
    pass_deals: int = 256,
    pass_worlds: int = 4,
    pass_candidates: int = 16,
    max_rollout_minutes: float = 5.5,
    consolidate_steps: int = 600,
    distill_steps: int = 2400,
    val_deals: int = 1024,
    val_worlds: int = 8,
    h2h_deals: int = 8192,
    compile_models: bool = True,
    seed: int = 2026,
) -> dict[str, Any]:
    vol.reload()
    os.makedirs("/vol/.cache/inductor", exist_ok=True)
    os.makedirs("/vol/.cache/triton", exist_ok=True)
    os.makedirs("/vol/v12", exist_ok=True)
    _preflight_check()

    result = _run_pipeline(
        device_str="cuda",
        models_dir="/app/models",
        core_dir="/app/src/core",
        out_dir="/vol/v12",
        rollout_rounds=rollout_rounds,
        pass_deals=pass_deals,
        pass_worlds=pass_worlds,
        pass_candidates=pass_candidates,
        max_rollout_minutes=max_rollout_minutes,
        consolidate_steps=consolidate_steps,
        distill_steps=distill_steps,
        val_deals=val_deals,
        val_worlds=val_worlds,
        h2h_deals=h2h_deals,
        compile_models=compile_models,
        seed=seed,
    )
    vol.commit()
    return result


@app.function(
    image=image,
    gpu="H100",
    timeout=900,
    volumes={"/vol": vol},
)
def distill_v4_8desc_h100(
    teacher_ckpt_path: str = "/vol/v12/pass_v4_teacher.pt",
    compat_ihbn_path: str = "/vol/v12/pass_v12_compat.ihbn",
    human_play_path: str = "/vol/data/human_meta_play_v2.ihbn",
    distill_steps: int = 4000,
    distill_lr: float = 2.2e-3,
    val_deals: int = 1024,
    val_worlds: int = 8,
    h2h_deals: int = 8192,
    compile_models: bool = True,
    seed: int = 2026,
) -> dict[str, Any]:
    vol.reload()
    os.makedirs("/vol/.cache/inductor", exist_ok=True)
    os.makedirs("/vol/.cache/triton", exist_ok=True)
    os.makedirs("/vol/v12", exist_ok=True)
    _preflight_check()

    result = _run_distill_v4_8desc_pipeline(
        teacher_ckpt_path=teacher_ckpt_path,
        compat_ihbn_path=compat_ihbn_path,
        human_play_path=human_play_path,
        device_str="cuda",
        models_dir="/app/models",
        core_dir="/app/src/core",
        out_dir="/vol/v12",
        out_filename="pass_v12_v4_8desc.ihbn",
        distill_steps=distill_steps,
        distill_lr=distill_lr,
        val_deals=val_deals,
        val_worlds=val_worlds,
        h2h_deals=h2h_deals,
        compile_models=compile_models,
        seed=seed,
    )
    vol.commit()
    return result


def _run_r2_human_zoo_pipeline(
    *,
    device_str: str = "cuda",
    models_dir: str = "/app/models",
    core_dir: str = "/app/src/core",
    out_dir: str = "/vol/v12",
    r1_teacher_ckpt_path: str = "/vol/v12/pass_v4_teacher.pt",
    r1_v4_ihbn_path: str = "/vol/v12/pass_v12_v4_8desc.ihbn",
    human_play_path: str = "/vol/data/human_meta_play_v2.ihbn",
    human_bundle_path: str = "/vol/data/human_play_v4_bundle.pt",
    out_filename: str = "pass_v12_v4_8desc_r2.ihbn",
    rules_id: int = 3,
    target_score: int = 75,
    # R2 Rollout DMC parameters (65% v10 neural + 35% real PlayOK hp_v2 + EmpiricalHumanPassModel)
    rollout_rounds: int = 400,
    pass_deals: int = 256,
    pass_worlds: int = 4,
    pass_candidates: int = 16,
    human_frac: float = 0.35,
    play_temp: float = 0.30,
    max_rollout_minutes: float = 4.5,
    # R2 Teacher fine-tuning / training parameters
    teacher_lr: float = 3.5e-4,
    teacher_min_lr: float = 2e-5,
    teacher_dropout: float = 0.05,
    online_update_every: int = 4,
    online_steps_per_burst: int = 8,
    online_batch: int = 2048,
    consolidate_steps: int = 600,
    consolidate_batch: int = 4096,
    # R2 8-Desc Distillation parameters
    bag_d: int = 128,
    ctx_d: int = 192,
    triple_res_dim: int = 32,
    distill_steps: int = 4000,
    distill_pairs_per_step: int = 1024,
    distill_lr: float = 2.2e-3,
    distill_qat_frac: float = 0.35,
    # Audit & Benchmark parameters (12,288 = exact 4,096 per direction left/right/across)
    val_deals: int = 1024,
    val_worlds: int = 8,
    h2h_deals: int = 12288,
    compile_models: bool = True,
    seed: int = 2027,
) -> dict[str, Any]:
    """Round-2 Human-Zoo-Hardened PassSetTransformerV4 -> 8-Desc Student + Per-Direction Forensic Audit.

    Trains R2 Teacher on 65% v10 neural + 35% real PlayOK Human-Meta (`hp_v2` PlayNet +
    `EmpiricalHumanPassModel` from `human_play_v4_bundle.pt`) + 6-regime realistic PlayOK75
    match scores, distills into 8-desc `ARCH_ID_PASS_V4` (`1,219,924 B`, `rules_id=3`), and runs
    a paired 4-arm (`v10`, `R1 v4_8desc`, `R2 v4_8desc_r2`, `R2 Teacher`) x 4-table x per-direction
    (`left`, `right`, `across`) forensic audit measuring dU, Q♠ capture, moon-against, and
    unguarded A♠/K♠ rates.
    """
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    for p in ("/app/ml", str(Path(__file__).resolve().parent)):
        if Path(p).is_dir() and p not in sys.path:
            sys.path.insert(0, p)

    import obs as obs_mod
    from gpu_env import (
        AS_INDEX,
        KS_INDEX,
        QS_INDEX,
        _EnvTables,
        _step_core,
        apply_passes_gpu,
        deal_hands_gpu,
        encode_pass_obs_gpu,
        encode_play_obs_gpu,
        heuristic_pass_gpu,
        heuristic_play_gpu,
        human_meta_pass_gpu,
        legal_mask_gpu,
        sparse_for_rules_id,
        step_gpu,
    )
    from gpu_models import PassNetGPU, cached_play_qat, frozen_ihbn
    from gpu_utility import GPUUtilityTable
    from human_meta import EmpiricalHumanPassModel
    from pass_v4_transformer import (
        ARCH_ID_PASS_V4,
        PassDistillationLossV4,
        PassDistillLossWeights,
        PassModelOutput,
        PassNetV4Student,
        PassSetTransformerV4,
        PassTeacherInputs,
        PassV4StudentConfig,
        PassV4TeacherConfig,
        canonical_triple_index_of_cards,
        compute_kept_profile_24,
        count_parameters,
        extract_pass_v4_inputs,
        frozen_pass_v4_ihbn,
        pass_dmc_ranking_loss,
        read_ihbn_pass_v4,
        swap_cd_hand_and_triple_perm,
    )

    t_start = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device_str)
    is_cuda = device.type == "cuda"
    if is_cuda:
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        gpu_name = torch.cuda.get_device_name(0)
        print(f"[pass_v4_r2] GPU={gpu_name} torch={torch.__version__}", flush=True)
    else:
        gpu_name = "cpu"

    amp_dtype = torch.bfloat16 if (is_cuda and torch.cuda.is_bf16_supported()) else None
    tb = _EnvTables.get(device)

    def _autocast():
        if amp_dtype is not None:
            return torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        return torch.no_grad() if not torch.is_grad_enabled() else torch.enable_grad()

    def _masked_log_softmax(logits: torch.Tensor, legal: torch.Tensor, temp: float) -> torch.Tensor:
        scaled = (logits.float() / max(1e-4, float(temp))).masked_fill(~legal, -1e9)
        return F.log_softmax(scaled, dim=1)

    def _set_cosine_lr(opt: torch.optim.Optimizer, step: int, total: int, lr_max: float, lr_min: float, warmup: int) -> float:
        if step < warmup:
            lr = lr_max * float(step + 1) / float(max(1, warmup))
        else:
            prog = min(1.0, float(step - warmup) / float(max(1, total - warmup)))
            lr = lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr
        return lr

    def _update_ema(src: nn.Module, dst: nn.Module, decay: float = 0.992) -> None:
        with torch.no_grad():
            for ps, pd in zip(src.parameters(), dst.parameters()):
                pd.mul_(decay).add_(ps, alpha=1.0 - decay)

    def _make_teacher_inp(hc13: torch.Tensor, pdir: torch.Tensor, scores_rel: torch.Tensor) -> PassTeacherInputs:
        B = hc13.shape[0]
        return PassTeacherInputs(
            hand_cards_13=hc13.long(),
            pass_dir=pdir.long(),
            scores_rel=scores_rel.float(),
            target_score=torch.full((B,), float(target_score), device=device, dtype=torch.float32),
            rules_id=torch.full((B,), int(rules_id), device=device, dtype=torch.long),
            allow_moon_minus_26=torch.full((B,), 0.0 if rules_id == 1 else 1.0, device=device, dtype=torch.float32),
            qs_breaks_hearts=torch.full((B,), 1.0 if rules_id == 3 else 0.0, device=device, dtype=torch.float32),
        )

    def _teacher_fwd_tensors(
        model: PassSetTransformerV4,
        hc13: torch.Tensor,
        pdir: torch.Tensor,
        scores_rel: torch.Tensor,
        kp24: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
        out = model(_make_teacher_inp(hc13, pdir, scores_rel), kept_profile_24=kp24)
        return out.scores, out.util_pred, out.ctx_emb

    # ------------------------------------------------------------------
    # 1. Load Anchors: v10, R1 v4_8desc (80d1449a), hp_v2, EmpiricalHumanPassModel, R1 Teacher
    # ------------------------------------------------------------------
    util_table = GPUUtilityTable(core_dir=core_dir).to(device)
    play_raw = (Path(models_dir) / "play.ihbn").read_bytes()
    pass_raw = (Path(models_dir) / "pass.ihbn").read_bytes()
    v10_pass_crc = zlib.crc32(pass_raw) & 0xFFFFFFFF

    play_v10 = frozen_ihbn(play_raw, device)
    pass_v10 = frozen_ihbn(pass_raw, device)
    v10_pass_rid = int(pass_v10.ihbn_rules_id)

    hp_v2_play = None
    if human_play_path and Path(human_play_path).is_file():
        hp_raw = Path(human_play_path).read_bytes()
        hp_v2_play = frozen_ihbn(hp_raw, device)
        print(
            f"[pass_v4_r2] Loaded hp_v2 PlayNet: {human_play_path} ({len(hp_raw):,} B, rid={hp_v2_play.ihbn_rules_id})",
            flush=True,
        )
    elif is_cuda:
        raise FileNotFoundError(f"Required PlayOK Human-Meta PlayNet missing on CUDA: {human_play_path}")
    else:
        print(f"[pass_v4_r2] CPU dry-run fallback: hp_v2 missing at {human_play_path}, using heuristic human-meta.", flush=True)

    emp_human_pass: EmpiricalHumanPassModel | None = None
    emp_pass_info: dict[str, Any] = {}
    if human_bundle_path and Path(human_bundle_path).is_file():
        raw_b = torch.load(human_bundle_path, map_location="cpu", weights_only=False)
        if "pass_model" not in raw_b:
            raise KeyError(f"Bundle {human_bundle_path} missing 'pass_model' key")
        emp_human_pass = EmpiricalHumanPassModel.from_dict(raw_b["pass_model"], device=device)
        emp_pass_info = dict(raw_b.get("pass_fit_info", {}))
        print(
            f"[pass_v4_r2] Loaded EmpiricalHumanPassModel from {human_bundle_path} "
            f"(n_real_passes={emp_pass_info.get('n_real_passes')}, "
            f"l1_gap={emp_pass_info.get('calibrated_l1_gap')}, "
            f"noise={emp_human_pass.noise_scale:.2f}, suit_corr={emp_human_pass.suit_corr_scale:.2f})",
            flush=True,
        )
    elif is_cuda:
        raise FileNotFoundError(f"Required PlayOK EmpiricalHumanPassModel bundle missing on CUDA: {human_bundle_path}")
    else:
        print(f"[pass_v4_r2] CPU dry-run fallback: human bundle missing at {human_bundle_path}, using human_meta_pass_gpu.", flush=True)

    r1_v4_frozen = None
    r1_v4_crc = 0
    if r1_v4_ihbn_path and Path(r1_v4_ihbn_path).is_file():
        r1_raw = Path(r1_v4_ihbn_path).read_bytes()
        r1_v4_crc = zlib.crc32(r1_raw) & 0xFFFFFFFF
        r1_v4_frozen = frozen_pass_v4_ihbn(r1_raw, device)
        print(
            f"[pass_v4_r2] Loaded R1 8-desc baseline: {r1_v4_ihbn_path} ({len(r1_raw):,} B, crc32=0x{r1_v4_crc:08x})",
            flush=True,
        )
    elif is_cuda:
        raise FileNotFoundError(f"Required R1 8-desc baseline missing on CUDA: {r1_v4_ihbn_path}")

    # Initialize R2 Teacher (warm-start from R1 Teacher checkpoint when present!)
    t_cfg = PassV4TeacherConfig(dropout=teacher_dropout)
    warm_started_r1_teacher = False
    if r1_teacher_ckpt_path and Path(r1_teacher_ckpt_path).is_file():
        ckpt = torch.load(r1_teacher_ckpt_path, map_location="cpu", weights_only=False)
        t_cfg_dict = dict(ckpt["teacher_cfg"])
        t_cfg_dict["dropout"] = teacher_dropout
        t_cfg = PassV4TeacherConfig(**t_cfg_dict)
        teacher = PassSetTransformerV4(t_cfg).to(device)
        teacher.load_state_dict(ckpt["teacher_state_dict"])
        warm_started_r1_teacher = True
        print(
            f"[pass_v4_r2] Warm-started R2 Teacher from {r1_teacher_ckpt_path} "
            f"({count_parameters(teacher):,} params, d_model={t_cfg.d_model}, dropout={teacher_dropout})",
            flush=True,
        )
    else:
        teacher = PassSetTransformerV4(t_cfg).to(device)
        print(
            f"[pass_v4_r2] Fresh R2 Teacher ({count_parameters(teacher):,} params; R1 ckpt not found at {r1_teacher_ckpt_path})",
            flush=True,
        )

    ema_teacher = copy.deepcopy(teacher).eval()
    for p in ema_teacher.parameters():
        p.requires_grad_(False)

    def _play_v10_policy(net, d208, s106, tac24):
        return net(d208, s106, tac24, policy_only=True)[0]

    def _hp_v2_policy(net, d208, s106, tac24):
        return net(d208, s106, tac24, policy_only=True)[0]

    rollout_pk = pass_deals * pass_worlds * pass_candidates
    if compile_models and is_cuda:
        play_rollout_fn = _try_compile(_play_v10_policy, fullgraph=True, dynamic=False, mode="default", name="r2_play_roll")
        play_eval_fn = _try_compile(_play_v10_policy, fullgraph=True, dynamic=True, mode="default", name="r2_play_eval")
        hp_rollout_fn = _try_compile(_hp_v2_policy, fullgraph=True, dynamic=False, mode="default", name="r2_hp_roll")
        hp_eval_fn = _try_compile(_hp_v2_policy, fullgraph=True, dynamic=True, mode="default", name="r2_hp_eval")
        step_core_rollout = _try_compile(_step_core, fullgraph=True, dynamic=False, mode="default", name="r2_step_roll")
        step_core_eval = _try_compile(_step_core, fullgraph=True, dynamic=True, mode="default", name="r2_step_eval")
        teacher_train_fwd = _try_compile(_teacher_fwd_tensors, fullgraph=False, dynamic=True, mode="default", name="r2_tea_tr")
        teacher_infer_fwd = _try_compile(_teacher_fwd_tensors, fullgraph=False, dynamic=True, mode="default", name="r2_tea_inf")
    else:
        play_rollout_fn = _play_v10_policy
        play_eval_fn = _play_v10_policy
        hp_rollout_fn = _hp_v2_policy
        hp_eval_fn = _hp_v2_policy
        step_core_rollout = _step_core
        step_core_eval = _step_core
        teacher_train_fwd = _teacher_fwd_tensors
        teacher_infer_fwd = _teacher_fwd_tensors

    # ------------------------------------------------------------------
    # Helpers: Opponent Passing, Active Candidate Proposal & CRN 65/35 Rollout
    # ------------------------------------------------------------------
    @torch.no_grad()
    def _sample_emp_human_passes(
        pre_hands: torch.Tensor,
        pdir: torch.Tensor,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        if emp_human_pass is not None:
            return emp_human_pass.sample(pre_hands, pass_dir=pdir, generator=generator)
        return human_meta_pass_gpu(pre_hands)

    @torch.no_grad()
    def _score_pass_v10(pre_hands: torch.Tensor, seat: int, pdir: torch.Tensor, mscores: torch.Tensor) -> torch.Tensor:
        h52, g54, hc13 = encode_pass_obs_gpu(
            pre_hands, seat, pdir, mscores, target_score=target_score, rules_id=v10_pass_rid
        )
        with _autocast():
            return pass_v10(h52, g54, hc13, pdir).float()

    @torch.no_grad()
    def _score_pass_r1(pre_hands: torch.Tensor, seat: int, pdir: torch.Tensor, mscores: torch.Tensor) -> torch.Tensor:
        assert r1_v4_frozen is not None
        h52, g54, hc13 = encode_pass_obs_gpu(
            pre_hands, seat, pdir, mscores, target_score=target_score, rules_id=rules_id
        )
        kp24 = compute_kept_profile_24(hc13)
        with _autocast():
            return r1_v4_frozen(h52, g54, hc13, pdir, kept_profile_24=kp24).float()

    @torch.no_grad()
    def _choose_passes_v10(
        pre_hands: torch.Tensor,
        pdir: torch.Tensor,
        mscores: torch.Tensor,
        *,
        explore_eps: float = 0.05,
        seats: tuple[int, ...] = (1, 2, 3),
    ) -> torch.Tensor:
        B = pre_hands.shape[0]
        chosen = torch.zeros((B, 4, 3), device=device, dtype=torch.long)
        for s in seats:
            h52, g54, hc13 = encode_pass_obs_gpu(
                pre_hands, s, pdir, mscores, target_score=target_score, rules_id=v10_pass_rid
            )
            with _autocast():
                sc = pass_v10(h52, g54, hc13, pdir).float()
            if explore_eps > 0.0:
                gumbel = -torch.log(-torch.log(torch.rand_like(sc).clamp_(1e-6, 1.0 - 1e-6)))
                noisy = sc + gumbel * 0.04
                use_noisy = (torch.rand(B, device=device) < explore_eps).unsqueeze(1)
                sc = torch.where(use_noisy, noisy, sc)
            chosen[:, s, :] = hc13.gather(1, tb.triples[sc.argmax(dim=1)])
        return chosen

    @torch.no_grad()
    def _choose_passes_teacher(
        model: PassSetTransformerV4,
        pre_hands: torch.Tensor,
        pdir: torch.Tensor,
        mscores: torch.Tensor,
        *,
        explore_eps: float = 0.05,
        seats: tuple[int, ...] = (1, 2, 3),
    ) -> torch.Tensor:
        B = pre_hands.shape[0]
        chosen = torch.zeros((B, 4, 3), device=device, dtype=torch.long)
        was_tr = model.training
        model.eval()
        for s in seats:
            t_inp, _, _, hc13 = extract_pass_v4_inputs(
                pre_hands, s, pdir, mscores, target_score=target_score, rules_id=rules_id
            )
            with _autocast():
                sc = model(t_inp).scores.float()
            if explore_eps > 0.0:
                gumbel = -torch.log(-torch.log(torch.rand_like(sc).clamp_(1e-6, 1.0 - 1e-6)))
                noisy = sc + gumbel * 0.04
                use_noisy = (torch.rand(B, device=device) < explore_eps).unsqueeze(1)
                sc = torch.where(use_noisy, noisy, sc)
            chosen[:, s, :] = hc13.gather(1, tb.triples[sc.argmax(dim=1)])
        if was_tr:
            model.train()
        return chosen

    @torch.no_grad()
    def _select_r2_candidates(
        pre_hands: torch.Tensor,
        pdir: torch.Tensor,
        mscores: torch.Tensor,
        hc13: torch.Tensor,
        teacher_model: PassSetTransformerV4 | None,
        *,
        K: int = 16,
        rng_gen: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Select K strictly distinct candidates: R2 EMA-Teacher top-6 (ε-Gumbel) + R1 v4_8desc top-3
        + v10 top-3 + heuristic + EmpiricalHumanPassModel + uniform random."""
        P = pre_hands.shape[0]
        prio = torch.rand((P, 286), device=device, generator=rng_gen, dtype=torch.float32)

        heur_cards = heuristic_pass_gpu(pre_hands, pdir)[:, 0, :]
        prio.scatter_(1, canonical_triple_index_of_cards(hc13, heur_cards).unsqueeze(1), 10.0)

        emp_cards = _sample_emp_human_passes(pre_hands, pdir, generator=rng_gen)[:, 0, :]
        prio.scatter_(1, canonical_triple_index_of_cards(hc13, emp_cards).unsqueeze(1), 12.0)

        v10_sc = _score_pass_v10(pre_hands, 0, pdir, mscores)
        prio.scatter_(1, torch.topk(v10_sc, k=min(3, K), dim=1).indices, 40.0)

        if r1_v4_frozen is not None:
            r1_sc = _score_pass_r1(pre_hands, 0, pdir, mscores)
            prio.scatter_(1, torch.topk(r1_sc, k=min(3, K), dim=1).indices, 65.0)

        if teacher_model is not None:
            was_tr = teacher_model.training
            teacher_model.eval()
            kp = compute_kept_profile_24(hc13)
            with _autocast():
                t_sc, _, _ = teacher_infer_fwd(teacher_model, hc13, pdir, mscores, kp)
            t_sc = t_sc.float()
            if was_tr:
                teacher_model.train()
            gumbel = -torch.log(-torch.log(torch.rand_like(t_sc).clamp_(1e-6, 1.0 - 1e-6)))
            noisy = t_sc + gumbel * 0.07
            use_n = (torch.rand(P, device=device, generator=rng_gen) < 0.25).unsqueeze(1)
            t_pick = torch.topk(torch.where(use_n, noisy, t_sc), k=min(6, K), dim=1).indices
            prio.scatter_(1, t_pick, 100.0)

        return torch.topk(prio, k=K, dim=1).indices

    @torch.no_grad()
    def _eval_candidates_crn_r2(
        pre_hands: torch.Tensor,
        pdir: torch.Tensor,
        mscores: torch.Tensor,
        hc13: torch.Tensor,
        cand_tri: torch.Tensor,
        *,
        W: int,
        opp_human_frac: float,
        temp: float,
        opp_teacher: PassSetTransformerV4 | None = None,
        opp_teacher_frac: float = 0.0,
        use_static_rollout_graph: bool = True,
        rng_gen: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, float]:
        """65% v10 Neural + 35% real PlayOK Human-Meta (`hp_v2` + `EmpiricalHumanPassModel`) CRN DMC."""
        P, K = cand_tri.shape
        PK = P * W * K

        keys = torch.rand((P, W, 52), device=device, generator=rng_gen).masked_fill(pre_hands[:, None, 0], 2.0)
        hidden = keys.argsort(dim=2)[:, :, :39].reshape(P * W, 3, 13)
        w_hands = pre_hands.repeat_interleave(W, dim=0)
        w_hands[:, 1:].zero_().scatter_(2, hidden, True)
        w_dir = pdir.repeat_interleave(W)
        w_scores = mscores.repeat_interleave(W, dim=0)

        opp_passes = _choose_passes_v10(
            w_hands, w_dir, w_scores, explore_eps=0.05 if temp > 0.2 else 0.0, seats=(1, 2, 3)
        )
        human_deals = round(P * opp_human_frac)
        human_world_start = (P - human_deals) * W

        if opp_teacher is not None and opp_teacher_frac > 0.0:
            self_deals = min(P - human_deals, round(P * opp_teacher_frac))
            if self_deals > 0:
                s_end = self_deals * W
                t_opp = _choose_passes_teacher(
                    opp_teacher, w_hands[:s_end], w_dir[:s_end], w_scores[:s_end],
                    explore_eps=0.05, seats=(1, 2, 3),
                )
                opp_passes[:s_end, 1:] = t_opp[:, 1:]

        if human_world_start < P * W:
            h_passes = _sample_emp_human_passes(
                w_hands[human_world_start:], w_dir[human_world_start:], generator=rng_gen
            )
            opp_passes[human_world_start:, 1:] = h_passes[:, 1:]

        exp_hands = w_hands.repeat_interleave(K, dim=0)
        exp_dir = w_dir.repeat_interleave(K, dim=0)
        exp_scores = w_scores.repeat_interleave(K, dim=0)
        exp_passes = opp_passes.repeat_interleave(K, dim=0)
        cand_flat = cand_tri.repeat_interleave(W, dim=0).reshape(PK)
        exp_passes[:, 0, :] = hc13.repeat_interleave(W * K, dim=0).gather(1, tb.triples[cand_flat])

        state = apply_passes_gpu(
            exp_hands, exp_dir, exp_passes, exp_scores,
            rules_id=rules_id, target_score=target_score,
        )
        is_static = use_static_rollout_graph and PK == rollout_pk
        p_fn = play_rollout_fn if is_static else play_eval_fn
        h_fn = hp_rollout_fn if is_static else hp_eval_fn
        s_core = step_core_rollout if is_static else step_core_eval
        human_sl = slice(human_world_start * K, PK)
        has_human = human_world_start < P * W
        human_view = state.batch_view(human_sl) if (has_human and hp_v2_play is None) else None

        models_to_cache = [play_v10] + ([hp_v2_play] if (has_human and hp_v2_play is not None) else [])
        with cached_play_qat(*models_to_cache):
            for step in range(52):
                legal = legal_mask_gpu(state)
                if step == 0 or step >= 48:
                    act = legal.long().argmax(dim=1)
                else:
                    d208, s106, tac24, _ = encode_play_obs_gpu(
                        state, legal_mask=legal,
                        tactical_dtype=amp_dtype if amp_dtype is not None else torch.float32,
                    )
                    with _autocast():
                        pol = p_fn(play_v10, d208, s106, tac24)
                    if has_human and hp_v2_play is not None:
                        s106_hp = sparse_for_rules_id(s106[human_sl], hp_v2_play.ihbn_rules_id, state.rules_id)
                        with _autocast():
                            pol_hp = h_fn(hp_v2_play, d208[human_sl], s106_hp, tac24[human_sl])
                        is_s0_h = (state.current_actor[human_sl] == 0).unsqueeze(1)
                        pol = pol.clone()
                        pol[human_sl] = torch.where(is_s0_h, pol[human_sl], pol_hp)
                    if temp > 1e-4:
                        u_rand = torch.rand((P * W, 1, 52), device=device, generator=rng_gen).clamp_(1e-6, 1.0 - 1e-6)
                        gumbel = -torch.log(-torch.log(u_rand))
                        logp = _masked_log_softmax(pol, legal, temp=temp)
                        act = (logp.view(P * W, K, 52) + gumbel).view(PK, 52).masked_fill(~legal, -1e9).argmax(dim=1)
                    else:
                        act = pol.float().masked_fill(~legal, -1e9).argmax(dim=1)
                    if human_view is not None:
                        human_view.step_idx = step
                        h_act = heuristic_play_gpu(human_view, legal[human_sl], human_meta=True)
                        act[human_sl] = torch.where(human_view.current_actor == 0, act[human_sl], h_act)
                step_gpu(state, act, core=s_core)

        u_end = util_table.u01_hand_outcome(
            state.match_scores, state.hand_points, target_score=target_score, rules_id=rules_id
        )
        world_u = u_end[:, 0].view(P, W, K)
        paired = world_u - world_u.mean(dim=2, keepdim=True)
        effect_raw = paired.mean(dim=1)
        if W > 1:
            noise = paired.var(dim=1).mean(dim=1, keepdim=True) / float(W)
            power = effect_raw.square().mean(dim=1, keepdim=True)
            shrink = (1.0 - noise / power.clamp_min(1e-12)).clamp(0.0, 1.0)
            effect_shrunk = effect_raw * shrink
            mean_shrink = float(shrink.mean().item())
        else:
            effect_shrunk = effect_raw
            mean_shrink = 1.0
        return effect_shrunk, effect_raw, mean_shrink

    def _eval_scores_on_dmc(scores_286: torch.Tensor, cand_tri: torch.Tensor, raw_eff: torch.Tensor) -> dict[str, float]:
        cand_sc = scores_286.float().gather(1, cand_tri)
        pred_best = cand_sc.argmax(dim=1)
        ora_best = raw_eff.argmax(dim=1)
        picked_u = raw_eff.gather(1, pred_best.unsqueeze(1)).squeeze(1)
        ora_u = raw_eff.gather(1, ora_best.unsqueeze(1)).squeeze(1)
        top3_pred = torch.topk(cand_sc, k=3, dim=1).indices
        ora_in_top3 = (top3_pred == ora_best.unsqueeze(1)).any(dim=1).float().mean()
        cp = cand_sc - cand_sc.mean(dim=1, keepdim=True)
        ct = raw_eff - raw_eff.mean(dim=1, keepdim=True)
        r = ((cp * ct).sum(dim=1) / (cp.norm(dim=1) * ct.norm(dim=1)).clamp_min(1e-8)).mean()
        return {
            "mean_u_rel": float(picked_u.mean().item()),
            "regret_vs_oracle": float((ora_u - picked_u).mean().item()),
            "oracle_top1_acc": float((pred_best == ora_best).float().mean().item()),
            "oracle_top3_acc": float(ora_in_top3.item()),
            "cand_pearson_r": float(r.item()),
        }

    # ------------------------------------------------------------------
    # 2. Fixed Strictly Unseen 65/35 Validation Set (Balanced Left/Right/Across)
    # ------------------------------------------------------------------
    print(
        f"\n=== R2 Phase 0: Fixed Unseen 65/35 Validation Set ({val_deals} deals x W={val_worlds} x K={pass_candidates}) ===",
        flush=True,
    )
    val_gen = torch.Generator(device=device).manual_seed(seed + 99991)
    val_pdir = torch.arange(val_deals, device=device, dtype=torch.long) % 3
    val_hands, val_pdir, val_scores = deal_hands_gpu(
        val_deals, device, rules_id=rules_id, target_score=target_score, pass_dir=val_pdir, generator=val_gen
    )
    val_h52_r3, val_g54_r3, val_hc13 = encode_pass_obs_gpu(
        val_hands, 0, val_pdir, val_scores, target_score=target_score, rules_id=rules_id
    )
    val_h52_r2, val_g54_r2, _ = encode_pass_obs_gpu(
        val_hands, 0, val_pdir, val_scores, target_score=target_score, rules_id=v10_pass_rid
    )
    val_kp24 = compute_kept_profile_24(val_hc13)
    val_cand_base = _select_r2_candidates(
        val_hands, val_pdir, val_scores, val_hc13, ema_teacher if warm_started_r1_teacher else None,
        K=pass_candidates, rng_gen=val_gen,
    )

    val_raw_chunks = []
    for s0 in range(0, val_deals, 128):
        s1 = min(val_deals, s0 + 128)
        _, ef_r, _ = _eval_candidates_crn_r2(
            val_hands[s0:s1], val_pdir[s0:s1], val_scores[s0:s1], val_hc13[s0:s1], val_cand_base[s0:s1],
            W=val_worlds, opp_human_frac=human_frac, temp=0.25,
            use_static_rollout_graph=False, rng_gen=val_gen,
        )
        val_raw_chunks.append(ef_r)
    val_raw_base = torch.cat(val_raw_chunks, dim=0)

    with torch.no_grad():
        with _autocast():
            v10_val_sc = pass_v10(val_h52_r2, val_g54_r2, val_hc13, val_pdir).float()
            r1_val_sc = (
                r1_v4_frozen(val_h52_r3, val_g54_r3, val_hc13, val_pdir, kept_profile_24=val_kp24).float()
                if r1_v4_frozen is not None
                else v10_val_sc
            )
            init_tea_sc, _, _ = teacher_infer_fwd(teacher, val_hc13, val_pdir, val_scores, val_kp24)
            init_tea_sc = init_tea_sc.float()
    v10_base_val = _eval_scores_on_dmc(v10_val_sc, val_cand_base, val_raw_base)
    r1_base_val = _eval_scores_on_dmc(r1_val_sc, val_cand_base, val_raw_base)
    init_tea_val = _eval_scores_on_dmc(init_tea_sc, val_cand_base, val_raw_base)
    print(
        f"[pass_v4_r2] 65/35 Val Baselines:\n"
        f"  v10            : regret={v10_base_val['regret_vs_oracle'] * 100:.3f}pp | top1={v10_base_val['oracle_top1_acc'] * 100:.1f}% | r={v10_base_val['cand_pearson_r']:.3f}\n"
        f"  R1 v4_8desc    : regret={r1_base_val['regret_vs_oracle'] * 100:.3f}pp | top1={r1_base_val['oracle_top1_acc'] * 100:.1f}% | r={r1_base_val['cand_pearson_r']:.3f}\n"
        f"  R1 Teacher init: regret={init_tea_val['regret_vs_oracle'] * 100:.3f}pp | top1={init_tea_val['oracle_top1_acc'] * 100:.1f}% | r={init_tea_val['cand_pearson_r']:.3f}",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 3. Phase 1: R2 65/35 Counterfactual DMC Rollouts + Teacher Training
    # ------------------------------------------------------------------
    print(
        f"\n=== R2 Phase 1: Human-Zoo-Hardened DMC Rollouts ({rollout_rounds} rounds x "
        f"P={pass_deals} x W={pass_worlds} x K={pass_candidates} = {rollout_rounds * rollout_pk:,} games, "
        f"{int(round((1.0 - human_frac) * 100))}% v10 Neural / {int(round(human_frac * 100))}% hp_v2+EmpHuman) ===",
        flush=True,
    )
    total_est_steps = (rollout_rounds // max(1, online_update_every)) * online_steps_per_burst + consolidate_steps
    opt_teacher = torch.optim.AdamW(
        teacher.parameters(),
        lr=teacher_lr,
        weight_decay=1e-2,
        betas=(0.9, 0.98),
        fused=is_cuda,
    )

    buf_cap = rollout_rounds * pass_deals
    buf_hc13 = torch.empty((buf_cap, 13), device=device, dtype=torch.int16)
    buf_dir = torch.empty((buf_cap,), device=device, dtype=torch.int8)
    buf_scores = torch.empty((buf_cap, 4), device=device, dtype=torch.int16)
    buf_cand = torch.empty((buf_cap, pass_candidates), device=device, dtype=torch.int16)
    buf_eff = torch.empty((buf_cap, pass_candidates), device=device, dtype=torch.float32)
    buf_len = 0

    teacher_step = 0
    best_val_regret = init_tea_val["regret_vs_oracle"] if warm_started_r1_teacher else 1e9
    best_teacher_state = copy.deepcopy(teacher.state_dict())

    def _teacher_train_step(batch_size: int) -> float:
        nonlocal teacher_step
        idx = torch.randint(0, buf_len, (batch_size,), device=device)
        hc13 = buf_hc13[idx].long()
        pdir = buf_dir[idx].long()
        sc_rel = buf_scores[idx].float()
        cand = buf_cand[idx].long()
        eff = buf_eff[idx]

        sw_mask = torch.rand((batch_size,), device=device) < 0.5
        if bool(sw_mask.any()):
            sw_hc13, _, tri_perm = swap_cd_hand_and_triple_perm(hc13)
            hc13 = torch.where(sw_mask.unsqueeze(1), sw_hc13, hc13)
            cand = torch.where(sw_mask.unsqueeze(1), tri_perm.gather(1, cand), cand)

        kp24 = compute_kept_profile_24(hc13)
        _set_cosine_lr(opt_teacher, teacher_step, total_est_steps, teacher_lr, teacher_min_lr, warmup=40)
        teacher.train()
        opt_teacher.zero_grad(set_to_none=True)
        with _autocast():
            sc286, util286, _ = teacher_train_fwd(teacher, hc13, pdir, sc_rel, kp24)
            loss = pass_dmc_ranking_loss(
                sc286, cand, eff, pass_temp=0.075, pass_kl_coef=0.25,
                util_pred_286=util286, util_coef=1.0,
            )
        loss.backward()
        nn.utils.clip_grad_norm_(teacher.parameters(), 1.0)
        opt_teacher.step()
        teacher_step += 1
        _update_ema(teacher, ema_teacher, decay=0.992 if teacher_step > 40 else 0.96)
        return float(loss.item())

    @torch.no_grad()
    def _eval_teacher_val(model: PassSetTransformerV4) -> dict[str, float]:
        was_tr = model.training
        model.eval()
        with _autocast():
            t_sc, _, _ = teacher_infer_fwd(model, val_hc13, val_pdir, val_scores, val_kp24)
        if was_tr:
            model.train()
        return _eval_scores_on_dmc(t_sc.float(), val_cand_base, val_raw_base)

    t_roll0 = time.perf_counter()
    games_generated = 0
    shrink_acc = 0.0
    rounds_done = 0
    last_t_loss = 0.0

    for r in range(rollout_rounds):
        elapsed_roll_min = (time.perf_counter() - t_roll0) / 60.0
        if r >= 40 and elapsed_roll_min >= max_rollout_minutes:
            print(
                f"[pass_v4_r2] reached rollout wall budget ({elapsed_roll_min:.2f} min >= {max_rollout_minutes:.2f} min) "
                f"at round {r}/{rollout_rounds}; moving to consolidation.",
                flush=True,
            )
            break

        # Exact balanced left / right / across directions every single round!
        pdir = (torch.arange(pass_deals, device=device, dtype=torch.long) + r) % 3
        pre_hands, pdir, mscores = deal_hands_gpu(
            pass_deals, device, rules_id=rules_id, target_score=target_score, pass_dir=pdir
        )
        _, _, hc13 = encode_pass_obs_gpu(
            pre_hands, 0, pdir, mscores, target_score=target_score, rules_id=rules_id
        )

        prop_model = ema_teacher if (warm_started_r1_teacher or (r >= 20 and teacher_step >= 16)) else None
        cand_tri = _select_r2_candidates(pre_hands, pdir, mscores, hc13, prop_model, K=pass_candidates)

        # In the 65% neural cohort: after round 60, mix 30% EMA-Teacher self-play passers + 35% v10 passers!
        opp_t = ema_teacher if (r >= 60 and teacher_step >= 60) else None
        opp_t_frac = 0.30 if opp_t is not None else 0.0

        eff_s, _, m_shrink = _eval_candidates_crn_r2(
            pre_hands, pdir, mscores, hc13, cand_tri,
            W=pass_worlds, opp_human_frac=human_frac, temp=play_temp,
            opp_teacher=opp_t, opp_teacher_frac=opp_t_frac,
            use_static_rollout_graph=True,
        )

        s0, s1 = buf_len, buf_len + pass_deals
        buf_hc13[s0:s1] = hc13.to(torch.int16)
        buf_dir[s0:s1] = pdir.to(torch.int8)
        buf_scores[s0:s1] = mscores.to(torch.int16)
        buf_cand[s0:s1] = cand_tri.to(torch.int16)
        buf_eff[s0:s1] = eff_s
        buf_len = s1
        rounds_done += 1
        games_generated += rollout_pk
        shrink_acc += m_shrink

        if buf_len >= online_batch and ((r + 1) % online_update_every == 0):
            for _ in range(online_steps_per_burst):
                last_t_loss = _teacher_train_step(online_batch)

        if (r + 1) % 40 == 0 or r == 0:
            dt = max(1e-6, time.perf_counter() - t_roll0)
            gps = games_generated / dt
            val_m = _eval_teacher_val(ema_teacher)
            if teacher_step > 0 and val_m["regret_vs_oracle"] < best_val_regret:
                best_val_regret = val_m["regret_vs_oracle"]
                best_teacher_state = copy.deepcopy(ema_teacher.state_dict())
            print(
                f"[r2 rollout {r + 1:3d}/{rollout_rounds}] deals={buf_len:,} games={games_generated:,} "
                f"({gps:,.0f} g/s) shrink={shrink_acc / rounds_done:.3f} t_step={teacher_step} "
                f"loss={last_t_loss:.4f} | val_regret={val_m['regret_vs_oracle'] * 100:.3f}pp "
                f"(R1={r1_base_val['regret_vs_oracle'] * 100:.3f}pp v10={v10_base_val['regret_vs_oracle'] * 100:.3f}pp)",
                flush=True,
            )

    t_roll_sec = time.perf_counter() - t_roll0
    rollout_gps = games_generated / max(1e-6, t_roll_sec)
    print(
        f"[pass_v4_r2] Rollouts done: {buf_len:,} deals, {games_generated:,} games in {t_roll_sec:.1f}s ({rollout_gps:,.0f} g/s)",
        flush=True,
    )

    # Consolidation over full R2 65/35 buffer
    print(f"\n=== R2 Phase 1b: Teacher Consolidation ({consolidate_steps} steps @ B={consolidate_batch}) ===", flush=True)
    t_cons0 = time.perf_counter()
    total_est_steps = teacher_step + consolidate_steps
    eff_cons_batch = min(consolidate_batch, buf_len)
    for cs in range(consolidate_steps):
        last_t_loss = _teacher_train_step(eff_cons_batch)
        if (cs + 1) % 100 == 0 or cs == consolidate_steps - 1:
            vm_live = _eval_teacher_val(teacher)
            vm_ema = _eval_teacher_val(ema_teacher)
            for mod, m in ((teacher, vm_live), (ema_teacher, vm_ema)):
                if m["regret_vs_oracle"] < best_val_regret:
                    best_val_regret = m["regret_vs_oracle"]
                    best_teacher_state = copy.deepcopy(mod.state_dict())
            print(
                f"[r2 consolidate {cs + 1:3d}/{consolidate_steps}] loss={last_t_loss:.4f} | "
                f"live={vm_live['regret_vs_oracle'] * 100:.3f}pp ema={vm_ema['regret_vs_oracle'] * 100:.3f}pp "
                f"(best={best_val_regret * 100:.3f}pp vs R1={r1_base_val['regret_vs_oracle'] * 100:.3f}pp)",
                flush=True,
            )
    t_cons_sec = time.perf_counter() - t_cons0
    teacher.load_state_dict(best_teacher_state)
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    os.makedirs(out_dir, exist_ok=True)
    r2_teacher_path = Path(out_dir) / "pass_v4_teacher_r2.pt"
    torch.save(
        {
            "teacher_cfg": t_cfg.__dict__,
            "teacher_state_dict": {k: v.cpu() for k, v in teacher.state_dict().items()},
            "rules_id": rules_id,
            "target_score": target_score,
            "human_frac": human_frac,
            "best_val_regret": best_val_regret,
        },
        r2_teacher_path,
    )
    print(f"[pass_v4_r2] Saved R2 Teacher checkpoint: {r2_teacher_path} (best val_regret={best_val_regret * 100:.3f}pp)", flush=True)

    # Free rollout buffer before distillation
    del buf_hc13, buf_dir, buf_scores, buf_cand, buf_eff, ema_teacher, opt_teacher
    if is_cuda:
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # 4. Phase 2: Sharp Scale-Calibrated 8-Desc Distillation + QAT Finish
    # ------------------------------------------------------------------
    val_track_n = 2048 if is_cuda else 16
    vt_gen = torch.Generator(device=device).manual_seed(seed + 424242)
    vt_dir = torch.arange(val_track_n, device=device, dtype=torch.long) % 3
    vt_hands, vt_dir, vt_scores = deal_hands_gpu(
        val_track_n, device, rules_id=rules_id, target_score=target_score, pass_dir=vt_dir, generator=vt_gen
    )
    vt_h52, vt_g54, vt_hc13 = encode_pass_obs_gpu(
        vt_hands, 0, vt_dir, vt_scores, target_score=target_score, rules_id=rules_id
    )
    vt_kp24 = compute_kept_profile_24(vt_hc13)
    vt_hands_sw = vt_hands[:, :, tb.cd_card_perm]
    vt_h52_sw, vt_g54_sw, vt_hc13_sw = encode_pass_obs_gpu(
        vt_hands_sw, 0, vt_dir, vt_scores, target_score=target_score, rules_id=rules_id
    )
    vt_kp24_sw = compute_kept_profile_24(vt_hc13_sw)
    _, _, vt_tri_perm = swap_cd_hand_and_triple_perm(vt_hc13)

    with torch.no_grad():
        with _autocast():
            vt_t_sc, _, _ = teacher_infer_fwd(teacher, vt_hc13, vt_dir, vt_scores, vt_kp24)
        vt_t_sc = vt_t_sc.float()
        vt_t_c = vt_t_sc - vt_t_sc.mean(dim=1, keepdim=True)
        vt_t_top1 = vt_t_sc.argmax(dim=1)
        vt_t_top3 = torch.topk(vt_t_sc, k=3, dim=1).indices
        t_top2 = torch.topk(vt_t_sc, k=2, dim=1).values
        t_std = float(vt_t_c.std().item())
        t_margin12 = float((t_top2[:, 0] - t_top2[:, 1]).mean().item())

    s_cfg = PassV4StudentConfig(
        bag_d=bag_d,
        ctx_d=ctx_d,
        triple_res_dim=triple_res_dim,
        with_triple_res=True,
        bridge_teacher_dim=t_cfg.d_model,
    )
    student = PassNetV4Student(s_cfg).to(device)
    v3_warm = PassNetGPU(bag_d=64, ctx_d=128).to(device)
    v3_warm.load_from_ihbn(pass_raw)
    if v10_pass_rid == 2 and rules_id == 3:
        row = 52 + obs_mod.GLOBAL_OFFSETS[50]
        with torch.no_grad():
            v3_warm.bag.weight[row].copy_(v3_warm.bag.weight[row + 2])
    student.warm_start_from_v3(v3_warm)
    del v3_warm
    assert student.triple_out is not None
    with torch.no_grad():
        student.triple_out.weight.normal_(0.0, 1e-3)
        student.triple_out.bias.zero_()

    distill_loss_fn = PassDistillationLossV4(
        PassDistillLossWeights(
            w_kl_full=6.0,
            w_kl_topk=18.0,
            w_l1_centered=2.5,
            w_bridge=0.20,
            temp=0.30,
            topk=16,
            topk_temp=0.12,
            l1_beta=0.05,
        )
    )
    opt_student = torch.optim.AdamW(
        student.parameters(),
        lr=distill_lr,
        weight_decay=1e-4,
        betas=(0.9, 0.99),
        fused=is_cuda,
    )

    @torch.no_grad()
    def _eval_fidelity(mod: nn.Module) -> dict[str, float]:
        was_tr = mod.training
        mod.eval()
        sc = mod(vt_h52, vt_g54, vt_hc13, vt_dir, kept_profile_24=vt_kp24).float()
        sc_sw = mod(vt_h52_sw, vt_g54_sw, vt_hc13_sw, vt_dir, kept_profile_24=vt_kp24_sw).float().gather(1, vt_tri_perm)
        if was_tr:
            mod.train()
        s_top1 = sc.argmax(dim=1)
        s_c = sc - sc.mean(dim=1, keepdim=True)
        r286 = float(((vt_t_c * s_c).sum(dim=1) / (vt_t_c.norm(dim=1) * s_c.norm(dim=1)).clamp_min(1e-8)).mean().item())
        t_best_sc = vt_t_sc.gather(1, vt_t_top1.unsqueeze(1)).squeeze(1)
        t_of_s_sc = vt_t_sc.gather(1, s_top1.unsqueeze(1)).squeeze(1)
        return {
            "top1_agree": float((s_top1 == vt_t_top1).float().mean().item()),
            "s_top1_in_t_top3": float((vt_t_top3 == s_top1.unsqueeze(1)).any(dim=1).float().mean().item()),
            "pearson_r_286": r286,
            "cd_top1_sym": float((sc_sw.argmax(dim=1) == s_top1).float().mean().item()),
            "teacher_logit_gap": float((t_best_sc - t_of_s_sc).mean().item()),
        }

    qat_start = int(round(distill_steps * (1.0 - distill_qat_frac)))
    best_qat_score = -1e9
    best_qat_state: dict[str, torch.Tensor] | None = None
    t_dist0 = time.perf_counter()
    print(
        f"\n=== R2 Phase 2: Sharp 8-Desc Distillation ({distill_steps} steps x {2 * distill_pairs_per_step} hands = "
        f"{distill_steps * 2 * distill_pairs_per_step:,} C<->D-paired hands, QAT @ step {qat_start}, T_std={t_std:.4f}) ===",
        flush=True,
    )
    for ds in range(distill_steps):
        if ds == qat_start:
            student.qat = True
            print(f"[r2_8desc] Enabled Factorized Integer-TF32 QAT at step {ds}/{distill_steps}", flush=True)

        _set_cosine_lr(opt_student, ds, distill_steps, distill_lr, 2e-5, warmup=120)
        f_dir = torch.randint(0, 3, (distill_pairs_per_step,), device=device, dtype=torch.long)
        f_hands, f_dir, f_scores = deal_hands_gpu(
            distill_pairs_per_step, device, rules_id=rules_id, target_score=target_score, pass_dir=f_dir
        )
        f_hands_sw = f_hands[:, :, tb.cd_card_perm]
        all_hands = torch.cat([f_hands, f_hands_sw], dim=0)
        all_dir = torch.cat([f_dir, f_dir], dim=0)
        all_scores = torch.cat([f_scores, f_scores], dim=0)

        s_h52, s_g54, s_hc13 = encode_pass_obs_gpu(
            all_hands, 0, all_dir, all_scores, target_score=target_score, rules_id=rules_id
        )
        s_kp24 = compute_kept_profile_24(s_hc13)

        with torch.no_grad():
            with _autocast():
                t_sc, _, t_ctx = teacher_infer_fwd(teacher, s_hc13, all_dir, all_scores, s_kp24)
            t_out = PassModelOutput(
                scores=t_sc,
                centered_scores=t_sc - t_sc.mean(dim=1, keepdim=True),
                util_pred=None,
                ctx_emb=t_ctx,
                card_emb=None,
            )

        student.train()
        opt_student.zero_grad(set_to_none=True)
        with _autocast():
            s_out = student(s_h52, s_g54, s_hc13, all_dir, kept_profile_24=s_kp24, return_output=True)
            losses = distill_loss_fn(s_out, t_out)
            loss = losses["total"]
        loss.backward()
        nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt_student.step()

        if (ds + 1) % 500 == 0 or ds == distill_steps - 1:
            fid = _eval_fidelity(student)
            if student.qat:
                skey = fid["pearson_r_286"] + 0.5 * fid["top1_agree"] - 2.0 * fid["teacher_logit_gap"]
                if skey > best_qat_score:
                    best_qat_score = skey
                    best_qat_state = copy.deepcopy(student.state_dict())
            print(
                f"[r2_8desc {ds + 1:4d}/{distill_steps}] qat={int(student.qat)} loss={float(loss.item()):.4f} | "
                f"r={fid['pearson_r_286']:.4f} top1={fid['top1_agree'] * 100:.1f}% "
                f"in_top3={fid['s_top1_in_t_top3'] * 100:.1f}% cd_sym={fid['cd_top1_sym'] * 100:.1f}% "
                f"t_gap={fid['teacher_logit_gap']:.4f}",
                flush=True,
            )

    t_dist_sec = time.perf_counter() - t_dist0
    if best_qat_state is not None:
        student.load_state_dict(best_qat_state)
    student.qat = True
    student.eval()

    # Export & verify R2 8-Descriptor ARCH_ID_PASS_V4 `.ihbn`
    r2_bytes = student.export_ihbn_v4(rules_id=rules_id)
    r2_crc = zlib.crc32(r2_bytes) & 0xFFFFFFFF
    parsed_r2 = read_ihbn_pass_v4(r2_bytes)
    assert parsed_r2["model_kind"] == 3
    assert parsed_r2["arch_id"] == ARCH_ID_PASS_V4
    assert parsed_r2["rules_id"] == rules_id
    assert len(parsed_r2["descriptors"]) == 8
    assert len(r2_bytes) == 1_219_924, f"Unexpected 8-desc size: {len(r2_bytes)}"

    r2_frozen = frozen_pass_v4_ihbn(r2_bytes, device)
    with torch.no_grad():
        qat_sc = student(vt_h52, vt_g54, vt_hc13, vt_dir, kept_profile_24=vt_kp24).float()
        frz_sc = r2_frozen(vt_h52, vt_g54, vt_hc13, vt_dir, kept_profile_24=vt_kp24).float()
        r2_export_err = float((qat_sc - frz_sc).abs().max().item())
    fid_r2_ihbn = _eval_fidelity(r2_frozen)

    r2_vol_path = Path(out_dir) / out_filename
    r2_vol_path.write_bytes(r2_bytes)
    print(
        f"\n[pass_v4_r2] Exported {r2_vol_path}: {len(r2_bytes):,} B | arch_id=0x{ARCH_ID_PASS_V4:08x} | "
        f"descs=8 | rules_id={rules_id} | crc32=0x{r2_crc:08x} | QAT-vs-IHBN max_err={r2_export_err:.3e} | "
        f"distill_sec={t_dist_sec:.1f}s\n"
        f"[pass_v4_r2] R2 Fidelity (286 triples, {val_track_n} unseen deals): "
        f"r={fid_r2_ihbn['pearson_r_286']:.4f} | top1={fid_r2_ihbn['top1_agree'] * 100:.1f}% | "
        f"in_top3={fid_r2_ihbn['s_top1_in_t_top3'] * 100:.1f}% | cd_sym={fid_r2_ihbn['cd_top1_sym'] * 100:.1f}%",
        flush=True,
    )

    # ------------------------------------------------------------------
    # 5. Phase 3: Unseen Union-16 DMC + 4-Arm x 4-Table x Per-Direction Forensic Audit
    # ------------------------------------------------------------------
    print(
        f"\n=== R2 Benchmark A: Unseen Union-16 Counterfactual DMC ({val_deals} deals x W={val_worlds}, 65/35 mix) ===",
        flush=True,
    )
    dmc_gen = torch.Generator(device=device).manual_seed(seed + 888888)
    t_pdir = torch.arange(val_deals, device=device, dtype=torch.long) % 3
    t_hands, t_pdir, t_scores = deal_hands_gpu(
        val_deals, device, rules_id=rules_id, target_score=target_score, pass_dir=t_pdir, generator=dmc_gen
    )
    t_h52_r3, t_g54_r3, t_hc13 = encode_pass_obs_gpu(t_hands, 0, t_pdir, t_scores, target_score=target_score, rules_id=rules_id)
    t_h52_r2, t_g54_r2, _ = encode_pass_obs_gpu(t_hands, 0, t_pdir, t_scores, target_score=target_score, rules_id=v10_pass_rid)
    t_kp24 = compute_kept_profile_24(t_hc13)

    with torch.no_grad():
        with _autocast():
            sc_v10_t = pass_v10(t_h52_r2, t_g54_r2, t_hc13, t_pdir).float()
            sc_r1_t = (
                r1_v4_frozen(t_h52_r3, t_g54_r3, t_hc13, t_pdir, kept_profile_24=t_kp24).float()
                if r1_v4_frozen is not None
                else sc_v10_t
            )
            sc_r2_t = r2_frozen(t_h52_r3, t_g54_r3, t_hc13, t_pdir, kept_profile_24=t_kp24).float()
            sc_tea_t, _, _ = teacher_infer_fwd(teacher, t_hc13, t_pdir, t_scores, t_kp24)
            sc_tea_t = sc_tea_t.float()

    u_prio = torch.rand((val_deals, 286), device=device, generator=dmc_gen)
    u_prio.scatter_(1, torch.topk(sc_v10_t, k=4, dim=1).indices, 20.0)
    u_prio.scatter_(1, torch.topk(sc_r1_t, k=4, dim=1).indices, 45.0)
    u_prio.scatter_(1, torch.topk(sc_r2_t, k=4, dim=1).indices, 75.0)
    u_prio.scatter_(1, torch.topk(sc_tea_t, k=4, dim=1).indices, 100.0)
    cand_u16 = torch.topk(u_prio, k=pass_candidates, dim=1).indices

    raw_chunks = []
    for s0 in range(0, val_deals, 128):
        s1 = min(val_deals, s0 + 128)
        _, ef_r, _ = _eval_candidates_crn_r2(
            t_hands[s0:s1], t_pdir[s0:s1], t_scores[s0:s1], t_hc13[s0:s1], cand_u16[s0:s1],
            W=val_worlds, opp_human_frac=human_frac, temp=0.25,
            use_static_rollout_graph=False, rng_gen=dmc_gen,
        )
        raw_chunks.append(ef_r)
    raw_u16 = torch.cat(raw_chunks, dim=0)

    def _paired_u16(a_sc: torch.Tensor, b_sc: torch.Tensor) -> dict[str, float]:
        ap = a_sc.gather(1, cand_u16).argmax(dim=1)
        bp = b_sc.gather(1, cand_u16).argmax(dim=1)
        diff = raw_u16.gather(1, ap.unsqueeze(1)).squeeze(1) - raw_u16.gather(1, bp.unsqueeze(1)).squeeze(1)
        m = float(diff.mean().item())
        se = float(diff.std(unbiased=True).item() / math.sqrt(len(diff)))
        return {"delta_u": m, "se": se, "t_stat": m / max(1e-9, se), "disagree_rate": float((ap != bp).float().mean().item())}

    dmc_metrics = {
        "v10": _eval_scores_on_dmc(sc_v10_t, cand_u16, raw_u16),
        "r1_v4_8desc": _eval_scores_on_dmc(sc_r1_t, cand_u16, raw_u16),
        "r2_v4_8desc": _eval_scores_on_dmc(sc_r2_t, cand_u16, raw_u16),
        "r2_teacher": _eval_scores_on_dmc(sc_tea_t, cand_u16, raw_u16),
        "r1_vs_v10": _paired_u16(sc_r1_t, sc_v10_t),
        "r2_vs_v10": _paired_u16(sc_r2_t, sc_v10_t),
        "r2_vs_r1": _paired_u16(sc_r2_t, sc_r1_t),
        "r2_vs_r2_teacher": _paired_u16(sc_r2_t, sc_tea_t),
        "r2_teacher_vs_r1": _paired_u16(sc_tea_t, sc_r1_t),
    }
    for k_name in ("v10", "r1_v4_8desc", "r2_v4_8desc", "r2_teacher"):
        m = dmc_metrics[k_name]
        print(
            f"  {k_name:14s}: regret={m['regret_vs_oracle'] * 100:.3f}pp | u_rel={m['mean_u_rel'] * 100:+.3f}pp | "
            f"top1={m['oracle_top1_acc'] * 100:.1f}% | top3={m['oracle_top3_acc'] * 100:.1f}% | r={m['cand_pearson_r']:.3f}",
            flush=True,
        )
    for pk in ("r1_vs_v10", "r2_vs_v10", "r2_vs_r1", "r2_vs_r2_teacher", "r2_teacher_vs_r1"):
        pm = dmc_metrics[pk]
        print(
            f"  {pk:18s}: dU = {pm['delta_u'] * 100:+.3f} ± {pm['se'] * 100:.3f}pp "
            f"(t={pm['t_stat']:+.2f}, dis={pm['disagree_rate'] * 100:.1f}%)",
            flush=True,
        )

    # ------------------------------------------------------------------
    # Benchmark B: Full-286 4-Arm x 4-Table x Per-Direction Forensic Audit
    # ------------------------------------------------------------------
    print(
        f"\n=== R2 Benchmark B: 4-Arm x 4-Table x Per-Direction Forensic Audit ({h2h_deals:,} deals = {h2h_deals // 3:,}/dir) ===",
        flush=True,
    )
    arm_names = ("v10", "r1_v4_8desc", "r2_v4_8desc", "r2_teacher")
    dir_names = ("left", "right", "across")

    @torch.no_grad()
    def _run_4way_forensic_h2h(
        *,
        n_deals: int,
        opp_mode: str,  # "neural" | "hp_v2_emp" | "human_heur"
        play_eval_temp: float,
        rng_seed: int,
    ) -> dict[str, Any]:
        gen = torch.Generator(device=device).manual_seed(rng_seed)
        h_dir = torch.arange(n_deals, device=device, dtype=torch.long) % 3
        h_hands, h_dir, h_scores = deal_hands_gpu(
            n_deals, device, rules_id=rules_id, target_score=target_score, pass_dir=h_dir, generator=gen
        )
        if opp_mode == "neural":
            opp_p = _choose_passes_v10(h_hands, h_dir, h_scores, explore_eps=0.0, seats=(1, 2, 3))
        elif opp_mode == "hp_v2_emp":
            opp_p = _sample_emp_human_passes(h_hands, h_dir, generator=gen)
        else:
            opp_p = human_meta_pass_gpu(h_hands)

        h52_r3, g54_r3, hc13 = encode_pass_obs_gpu(h_hands, 0, h_dir, h_scores, target_score=target_score, rules_id=rules_id)
        h52_r2, g54_r2, _ = encode_pass_obs_gpu(h_hands, 0, h_dir, h_scores, target_score=target_score, rules_id=v10_pass_rid)
        kp24 = compute_kept_profile_24(hc13)

        with _autocast():
            sc_v10 = pass_v10(h52_r2, g54_r2, hc13, h_dir).float()
            sc_r1 = (
                r1_v4_frozen(h52_r3, g54_r3, hc13, h_dir, kept_profile_24=kp24).float()
                if r1_v4_frozen is not None
                else sc_v10
            )
            sc_r2 = r2_frozen(h52_r3, g54_r3, hc13, h_dir, kept_profile_24=kp24).float()
            sc_tea, _, _ = teacher_infer_fwd(teacher, hc13, h_dir, h_scores, kp24)
            sc_tea = sc_tea.float()

        tris = [sc_v10.argmax(dim=1), sc_r1.argmax(dim=1), sc_r2.argmax(dim=1), sc_tea.argmax(dim=1)]
        arms_tri = torch.stack(tris, dim=1)  # [N, 4]
        K_arm = 4
        exp_hands = h_hands.repeat_interleave(K_arm, dim=0)
        exp_dir = h_dir.repeat_interleave(K_arm, dim=0)
        exp_scores = h_scores.repeat_interleave(K_arm, dim=0)
        exp_passes = opp_p.repeat_interleave(K_arm, dim=0)
        exp_passes[:, 0, :] = hc13.repeat_interleave(K_arm, dim=0).gather(1, tb.triples[arms_tri.reshape(-1)])

        # Per-deal x per-arm forensic collectors
        u0_list, pts_list = [], []
        qs_nm_list, qs_all_list = [], []
        sa_list, sf_list = [], []
        ug_post_list, ug_kept_list = [], []
        dealt_qs_list, passed_qs_list = [], []
        dealt_aks_list, passed_aks_list = [], []
        minor_void_list = []

        chunk_deals = 4096
        use_hp_v2 = opp_mode == "hp_v2_emp" and hp_v2_play is not None
        models_to_cache = [play_v10] + ([hp_v2_play] if use_hp_v2 else [])
        with cached_play_qat(*models_to_cache):
            for c0 in range(0, n_deals, chunk_deals):
                c1 = min(n_deals, c0 + chunk_deals)
                cn = c1 - c0
                g0, g1 = c0 * K_arm, c1 * K_arm
                st = apply_passes_gpu(
                    exp_hands[g0:g1], exp_dir[g0:g1], exp_passes[g0:g1], exp_scores[g0:g1],
                    rules_id=rules_id, target_score=target_score,
                )

                # Capture pre-play post-pass & kept-10 structural forensics BEFORE step_gpu mutates st.hands!
                pre_h0 = exp_hands[g0:g1, 0, :]
                post_h0 = st.hands[:, 0, :]
                out_h0 = st.out_cards[:, 0, :]
                kept_h0 = pre_h0 & (~out_h0)

                post_spades = post_h0[:, 26:39].sum(dim=1)
                post_has_aks = post_h0[:, KS_INDEX] | post_h0[:, AS_INDEX]
                post_has_qs = post_h0[:, QS_INDEX]
                ug_post = post_has_aks & (~post_has_qs) & (post_spades <= 3)

                kept_spades = kept_h0[:, 26:39].sum(dim=1)
                kept_has_aks = kept_h0[:, KS_INDEX] | kept_h0[:, AS_INDEX]
                kept_has_qs = kept_h0[:, QS_INDEX]
                ug_kept = kept_has_aks & (~kept_has_qs) & (kept_spades <= 2)

                dealt_qs = pre_h0[:, QS_INDEX]
                passed_qs = out_h0[:, QS_INDEX]
                dealt_aks = pre_h0[:, KS_INDEX] | pre_h0[:, AS_INDEX]
                passed_aks = out_h0[:, KS_INDEX] | out_h0[:, AS_INDEX]
                kept_minor_void = (kept_h0[:, 0:13].sum(dim=1) == 0) | (kept_h0[:, 13:26].sum(dim=1) == 0)

                for step in range(52):
                    legal = legal_mask_gpu(st)
                    if step == 0 or step >= 48:
                        act = legal.long().argmax(dim=1)
                    else:
                        d208, s106, tac24, _ = encode_play_obs_gpu(
                            st, legal_mask=legal,
                            tactical_dtype=amp_dtype if amp_dtype is not None else torch.float32,
                        )
                        with _autocast():
                            pol = play_eval_fn(play_v10, d208, s106, tac24)
                        if use_hp_v2:
                            s106_hp = sparse_for_rules_id(s106, hp_v2_play.ihbn_rules_id, st.rules_id)
                            with _autocast():
                                pol_hp = hp_eval_fn(hp_v2_play, d208, s106_hp, tac24)
                            pol = torch.where((st.current_actor == 0).unsqueeze(1), pol, pol_hp)
                        if play_eval_temp > 1e-4:
                            u_r = torch.rand((cn, 1, 52), device=device, generator=gen).clamp_(1e-6, 1.0 - 1e-6)
                            gumbel = -torch.log(-torch.log(u_r))
                            logp = _masked_log_softmax(pol, legal, temp=play_eval_temp)
                            act = (logp.view(cn, K_arm, 52) + gumbel).view(cn * K_arm, 52).masked_fill(~legal, -1e9).argmax(dim=1)
                        else:
                            act = pol.float().masked_fill(~legal, -1e9).argmax(dim=1)
                        if opp_mode == "human_heur" or (opp_mode == "hp_v2_emp" and hp_v2_play is None):
                            h_act = heuristic_play_gpu(st, legal, human_meta=True)
                            act = torch.where(st.current_actor == 0, act, h_act)
                    step_gpu(st, act, core=step_core_eval)

                u_end = util_table.u01_hand_outcome(
                    st.match_scores, st.hand_points, target_score=target_score, rules_id=rules_id
                )
                any_moon = (st.hand_points == 26).any(dim=1)
                shot_for = st.hand_points[:, 0] == 26
                shot_against = (st.hand_points[:, 1:] == 26).any(dim=1)
                qs_all = st.queen_captor == 0
                qs_nm = qs_all & (~any_moon)
                eff_pts = torch.where(shot_for, 0, torch.where(shot_against, 26, st.hand_points[:, 0])).float()

                u0_list.append(u_end[:, 0].view(cn, K_arm))
                pts_list.append(eff_pts.view(cn, K_arm))
                qs_nm_list.append(qs_nm.view(cn, K_arm))
                qs_all_list.append(qs_all.view(cn, K_arm))
                sa_list.append(shot_against.view(cn, K_arm))
                sf_list.append(shot_for.view(cn, K_arm))
                ug_post_list.append(ug_post.view(cn, K_arm))
                ug_kept_list.append(ug_kept.view(cn, K_arm))
                dealt_qs_list.append(dealt_qs.view(cn, K_arm))
                passed_qs_list.append(passed_qs.view(cn, K_arm))
                dealt_aks_list.append(dealt_aks.view(cn, K_arm))
                passed_aks_list.append(passed_aks.view(cn, K_arm))
                minor_void_list.append(kept_minor_void.view(cn, K_arm))

        u0 = torch.cat(u0_list, dim=0)
        pts = torch.cat(pts_list, dim=0)
        qs_nm = torch.cat(qs_nm_list, dim=0)
        qs_all = torch.cat(qs_all_list, dim=0)
        sa = torch.cat(sa_list, dim=0)
        sf = torch.cat(sf_list, dim=0)
        ug_post = torch.cat(ug_post_list, dim=0)
        ug_kept = torch.cat(ug_kept_list, dim=0)
        d_qs = torch.cat(dealt_qs_list, dim=0)
        p_qs = torch.cat(passed_qs_list, dim=0)
        d_aks = torch.cat(dealt_aks_list, dim=0)
        p_aks = torch.cat(passed_aks_list, dim=0)
        m_void = torch.cat(minor_void_list, dim=0)

        def _agg_slice(mask: torch.Tensor) -> dict[str, Any]:
            n_m = int(mask.sum().item())
            u_s = u0[mask]
            pts_s = pts[mask]
            qnm_s = qs_nm[mask]
            qall_s = qs_all[mask]
            sa_s = sa[mask]
            sf_s = sf[mask]
            ugp_s = ug_post[mask]
            ugk_s = ug_kept[mask]
            dqs_s = d_qs[mask]
            pqs_s = p_qs[mask]
            daks_s = d_aks[mask]
            paks_s = p_aks[mask]
            mv_s = m_void[mask]

            def _cmp(i_a: int, i_b: int) -> dict[str, float]:
                diff = u_s[:, i_a] - u_s[:, i_b]
                m_v = float(diff.mean().item())
                se_v = float(diff.std(unbiased=True).item() / math.sqrt(max(1, n_m)))
                dis_m = tris[i_a][mask] != tris[i_b][mask]
                return {
                    "mean_u_a": float(u_s[:, i_a].mean().item()),
                    "mean_u_b": float(u_s[:, i_b].mean().item()),
                    "delta_u": m_v,
                    "se": se_v,
                    "t_stat": m_v / max(1e-9, se_v),
                    "disagree_rate": float(dis_m.float().mean().item()),
                    "delta_u_on_disagree": float(diff[dis_m].mean().item()) if bool(dis_m.any()) else 0.0,
                }

            arms_out: dict[str, Any] = {}
            for i, aname in enumerate(arm_names):
                ugp_cnt = float(ugp_s[:, i].sum().item())
                dqs_cnt = float(dqs_s[:, i].sum().item())
                daks_cnt = float(daks_s[:, i].sum().item())
                arms_out[aname] = {
                    "mean_u": float(u_s[:, i].mean().item()),
                    "avg_pts_s0": float(pts_s[:, i].mean().item()),
                    "qs_cap_non_moon_rate": float(qnm_s[:, i].float().mean().item()),
                    "qs_cap_all_rate": float(qall_s[:, i].float().mean().item()),
                    "shot_against_rate": float(sa_s[:, i].float().mean().item()),
                    "shot_for_rate": float(sf_s[:, i].float().mean().item()),
                    "unguarded_aks_post_rate": float(ugp_s[:, i].float().mean().item()),
                    "unguarded_aks_kept_rate": float(ugk_s[:, i].float().mean().item()),
                    "qs_rate_given_unguarded_aks": float((qnm_s[:, i] & ugp_s[:, i]).sum().item() / max(1.0, ugp_cnt)),
                    "passed_qs_given_dealt": float((pqs_s[:, i] & dqs_s[:, i]).sum().item() / max(1.0, dqs_cnt)),
                    "passed_aks_given_dealt": float((paks_s[:, i] & daks_s[:, i]).sum().item() / max(1.0, daks_cnt)),
                    "kept_minor_void_rate": float(mv_s[:, i].float().mean().item()),
                }

            return {
                "n_deals": n_m,
                "arms": arms_out,
                "r1_vs_v10": _cmp(1, 0),
                "r2_vs_v10": _cmp(2, 0),
                "r2_vs_r1": _cmp(2, 1),
                "r2_teacher_vs_v10": _cmp(3, 0),
                "r2_teacher_vs_r1": _cmp(3, 1),
                "r2_vs_r2_teacher": _cmp(2, 3),
            }

        all_mask = torch.ones((n_deals,), device=device, dtype=torch.bool)
        return {
            "overall": _agg_slice(all_mask),
            "by_dir": {
                dir_names[d]: _agg_slice(h_dir == d)
                for d in range(3)
            },
        }

    table_specs = [
        ("neural_crn_t015", "Neural Table (v10 play + v10 pass, T=0.15 CRN)", "neural", 0.15, seed + 601),
        ("neural_greedy_t0", "Neural Table (v10 play + v10 pass, Greedy T=0)", "neural", 0.0, seed + 602),
        ("human_hp_v2_emp_t015", "PlayOK Human-Meta Table (hp_v2 play + EmpiricalHumanPassModel, T=0.15)", "hp_v2_emp", 0.15, seed + 603),
        ("human_heur_t015", "Human-Meta Heuristic Table (heur play + human_meta pass, T=0.15)", "human_heur", 0.15, seed + 604),
    ]

    h2h_results: dict[str, Any] = {}
    for key, label, mode, temp_v, rseed in table_specs:
        res_t = _run_4way_forensic_h2h(n_deals=h2h_deals, opp_mode=mode, play_eval_temp=temp_v, rng_seed=rseed)
        h2h_results[key] = res_t
        ov = res_t["overall"]
        print(f"\n[{label} | {h2h_deals:,} duplicate deals]", flush=True)
        for ck in ("r1_vs_v10", "r2_vs_v10", "r2_vs_r1", "r2_teacher_vs_v10", "r2_vs_r2_teacher"):
            m = ov[ck]
            print(
                f"  OVERALL {ck:18s}: dU = {m['delta_u'] * 100:+.3f} ± {m['se'] * 100:.3f}pp "
                f"(t={m['t_stat']:+.2f}) | dis={m['disagree_rate'] * 100:.1f}%",
                flush=True,
            )
        for dn in dir_names:
            dm = res_t["by_dir"][dn]
            m_r1 = dm["r1_vs_v10"]
            m_r2 = dm["r2_vs_v10"]
            m_21 = dm["r2_vs_r1"]
            a_v10 = dm["arms"]["v10"]
            a_r1 = dm["arms"]["r1_v4_8desc"]
            a_r2 = dm["arms"]["r2_v4_8desc"]
            print(
                f"  DIR={dn:6s} ({dm['n_deals']:,}): "
                f"R1-v10={m_r1['delta_u'] * 100:+.2f}pp(t={m_r1['t_stat']:+.2f}) | "
                f"R2-v10={m_r2['delta_u'] * 100:+.2f}pp(t={m_r2['t_stat']:+.2f}) | "
                f"R2-R1={m_21['delta_u'] * 100:+.2f}pp(t={m_21['t_stat']:+.2f}) | "
                f"Q♠[v10/R1/R2]={a_v10['qs_cap_non_moon_rate'] * 100:.1f}/{a_r1['qs_cap_non_moon_rate'] * 100:.1f}/{a_r2['qs_cap_non_moon_rate'] * 100:.1f}% | "
                f"SA={a_v10['shot_against_rate'] * 100:.2f}/{a_r1['shot_against_rate'] * 100:.2f}/{a_r2['shot_against_rate'] * 100:.2f}% | "
                f"ugAK={a_v10['unguarded_aks_post_rate'] * 100:.1f}/{a_r1['unguarded_aks_post_rate'] * 100:.1f}/{a_r2['unguarded_aks_post_rate'] * 100:.1f}%",
                flush=True,
            )

    total_wall_sec = time.perf_counter() - t_start
    summary: dict[str, Any] = {
        "mode": "r2_human_zoo_v4_8desc",
        "gpu": gpu_name,
        "total_wall_sec": total_wall_sec,
        "rollout_sec": t_roll_sec,
        "rollout_deals": buf_len,
        "rollout_games": games_generated,
        "rollout_games_per_sec": rollout_gps,
        "consolidate_sec": t_cons_sec,
        "distill_sec": t_dist_sec,
        "human_frac": human_frac,
        "warm_started_r1_teacher": warm_started_r1_teacher,
        "emp_pass_info": emp_pass_info,
        "v10_pass_crc32": f"0x{v10_pass_crc:08x}",
        "r1_v4_crc32": f"0x{r1_v4_crc:08x}" if r1_v4_frozen is not None else None,
        "r2_v4_arch_id": f"0x{ARCH_ID_PASS_V4:08x}",
        "r2_v4_bytes": len(r2_bytes),
        "r2_v4_crc32": f"0x{r2_crc:08x}",
        "r2_v4_vol_path": str(r2_vol_path),
        "r2_teacher_vol_path": str(r2_teacher_path),
        "r2_v4_desc_shapes": [(d["op"], d["rows"], d["cols"]) for d in parsed_r2["descriptors"]],
        "qat_vs_ihbn_max_err": r2_export_err,
        "distill_hands_seen": distill_steps * 2 * distill_pairs_per_step,
        "r2_teacher_score_std": t_std,
        "r2_teacher_margin12": t_margin12,
        "val_base_65_35": {
            "v10": v10_base_val,
            "r1_v4_8desc": r1_base_val,
            "r1_teacher_init": init_tea_val,
            "r2_teacher_best_regret": best_val_regret,
        },
        "fidelity_r2_8desc": fid_r2_ihbn,
        "eval_dmc_union16_65_35": dmc_metrics,
        "eval_forensic_h2h": h2h_results,
    }
    (Path(out_dir) / "pass_v4_r2_summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\n[pass_v4_r2] ALL DONE in {total_wall_sec:.1f}s ({total_wall_sec / 60.0:.2f} min)!", flush=True)
    return {"summary": summary, "v4_8desc_r2_ihbn_bytes": r2_bytes}


@app.function(
    image=image,
    gpu="H100",
    timeout=1800,
    volumes={"/vol": vol},
)
def train_r2_human_zoo_h100(
    r1_teacher_ckpt_path: str = "/vol/v12/pass_v4_teacher.pt",
    r1_v4_ihbn_path: str = "/vol/v12/pass_v12_v4_8desc.ihbn",
    human_play_path: str = "/vol/data/human_meta_play_v2.ihbn",
    human_bundle_path: str = "/vol/data/human_play_v4_bundle.pt",
    rollout_rounds: int = 400,
    pass_deals: int = 256,
    pass_worlds: int = 4,
    pass_candidates: int = 16,
    human_frac: float = 0.35,
    max_rollout_minutes: float = 4.5,
    teacher_lr: float = 3.5e-4,
    consolidate_steps: int = 600,
    distill_steps: int = 4000,
    distill_lr: float = 2.2e-3,
    val_deals: int = 1024,
    val_worlds: int = 8,
    h2h_deals: int = 12288,
    compile_models: bool = True,
    seed: int = 2027,
) -> dict[str, Any]:
    vol.reload()
    os.makedirs("/vol/.cache/inductor", exist_ok=True)
    os.makedirs("/vol/.cache/triton", exist_ok=True)
    os.makedirs("/vol/v12", exist_ok=True)
    _preflight_check()

    result = _run_r2_human_zoo_pipeline(
        device_str="cuda",
        models_dir="/app/models",
        core_dir="/app/src/core",
        out_dir="/vol/v12",
        r1_teacher_ckpt_path=r1_teacher_ckpt_path,
        r1_v4_ihbn_path=r1_v4_ihbn_path,
        human_play_path=human_play_path,
        human_bundle_path=human_bundle_path,
        out_filename="pass_v12_v4_8desc_r2.ihbn",
        rollout_rounds=rollout_rounds,
        pass_deals=pass_deals,
        pass_worlds=pass_worlds,
        pass_candidates=pass_candidates,
        human_frac=human_frac,
        max_rollout_minutes=max_rollout_minutes,
        teacher_lr=teacher_lr,
        consolidate_steps=consolidate_steps,
        distill_steps=distill_steps,
        distill_lr=distill_lr,
        val_deals=val_deals,
        val_worlds=val_worlds,
        h2h_deals=h2h_deals,
        compile_models=compile_models,
        seed=seed,
    )
    vol.commit()
    return result


@app.local_entrypoint()
def main(
    r2_human_zoo: bool = False,
    r1_teacher_ckpt: str = "/vol/v12/pass_v4_teacher.pt",
    r1_v4_ihbn_path: str = "/vol/v12/pass_v12_v4_8desc.ihbn",
    human_bundle_path: str = "/vol/data/human_play_v4_bundle.pt",
    human_frac: float = 0.35,
    r2_teacher_lr: float = 3.5e-4,
    r2_max_rollout_minutes: float = 4.5,
    r2_h2h_deals: int = 12288,
    distill_v4_8desc_from: str = "",
    compat_ihbn_path: str = "/vol/v12/pass_v12_compat.ihbn",
    human_play_path: str = "/vol/data/human_meta_play_v2.ihbn",
    v4_distill_steps: int = 4000,
    v4_distill_lr: float = 2.2e-3,
    rollout_rounds: int = 400,
    pass_deals: int = 256,
    pass_worlds: int = 4,
    pass_candidates: int = 16,
    max_rollout_minutes: float = 5.5,
    consolidate_steps: int = 600,
    distill_steps: int = 2400,
    val_deals: int = 1024,
    val_worlds: int = 8,
    h2h_deals: int = 8192,
    no_compile: bool = False,
    seed: int = 2026,
    local_out: str = "/tmp/pass_v12_compat.ihbn",
):
    if r2_human_zoo:
        res = train_r2_human_zoo_h100.remote(
            r1_teacher_ckpt_path=r1_teacher_ckpt,
            r1_v4_ihbn_path=r1_v4_ihbn_path,
            human_play_path=human_play_path,
            human_bundle_path=human_bundle_path,
            rollout_rounds=rollout_rounds,
            pass_deals=pass_deals,
            pass_worlds=pass_worlds,
            pass_candidates=pass_candidates,
            human_frac=human_frac,
            max_rollout_minutes=r2_max_rollout_minutes,
            teacher_lr=r2_teacher_lr,
            consolidate_steps=consolidate_steps,
            distill_steps=v4_distill_steps,
            distill_lr=v4_distill_lr,
            val_deals=val_deals,
            val_worlds=val_worlds,
            h2h_deals=r2_h2h_deals,
            compile_models=not no_compile,
            seed=seed + 1 if seed == 2026 else seed,
        )
        r2_bytes: bytes = res["v4_8desc_r2_ihbn_bytes"]
        summary: dict[str, Any] = res["summary"]
        out_path = Path(local_out if local_out != "/tmp/pass_v12_compat.ihbn" else "/tmp/pass_v12_v4_8desc_r2.ihbn")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(r2_bytes)
        crc = zlib.crc32(r2_bytes) & 0xFFFFFFFF
        summary["local_ihbn_path"] = str(out_path)
        summary["local_ihbn_bytes"] = len(r2_bytes)
        summary["local_ihbn_crc32"] = f"0x{crc:08x}"
        Path("/tmp/pass_v4_r2_summary.json").write_text(json.dumps(summary, indent=2))
        print("\n=== FINAL R2 HUMAN-ZOO SUMMARY JSON ===", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
        print(f"\nWrote {out_path} ({len(r2_bytes):,} bytes, crc32=0x{crc:08x})", flush=True)
        return

    if distill_v4_8desc_from:
        res = distill_v4_8desc_h100.remote(
            teacher_ckpt_path=distill_v4_8desc_from,
            compat_ihbn_path=compat_ihbn_path,
            human_play_path=human_play_path,
            distill_steps=v4_distill_steps,
            distill_lr=v4_distill_lr,
            val_deals=val_deals,
            val_worlds=val_worlds,
            h2h_deals=h2h_deals,
            compile_models=not no_compile,
            seed=seed,
        )
        v4_bytes: bytes = res["v4_8desc_ihbn_bytes"]
        summary: dict[str, Any] = res["summary"]
        out_path = Path(local_out if local_out != "/tmp/pass_v12_compat.ihbn" else "/tmp/pass_v12_v4_8desc.ihbn")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_bytes(v4_bytes)
        crc = zlib.crc32(v4_bytes) & 0xFFFFFFFF
        summary["local_ihbn_path"] = str(out_path)
        summary["local_ihbn_bytes"] = len(v4_bytes)
        summary["local_ihbn_crc32"] = f"0x{crc:08x}"
        Path("/tmp/pass_v4_8desc_summary.json").write_text(json.dumps(summary, indent=2))
        print("\n=== FINAL 8-DESC SUMMARY JSON ===", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
        print(f"\nWrote {out_path} ({len(v4_bytes):,} bytes, crc32=0x{crc:08x})", flush=True)
        return

    res = train_and_distill_pass_v4_h100.remote(
        rollout_rounds=rollout_rounds,
        pass_deals=pass_deals,
        pass_worlds=pass_worlds,
        pass_candidates=pass_candidates,
        max_rollout_minutes=max_rollout_minutes,
        consolidate_steps=consolidate_steps,
        distill_steps=distill_steps,
        val_deals=val_deals,
        val_worlds=val_worlds,
        h2h_deals=h2h_deals,
        compile_models=not no_compile,
        seed=seed,
    )
    compat_bytes: bytes = res["compat_ihbn_bytes"]
    summary = res["summary"]

    out_path = Path(local_out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(compat_bytes)
    crc = zlib.crc32(compat_bytes) & 0xFFFFFFFF
    summary["local_ihbn_path"] = str(out_path)
    summary["local_ihbn_bytes"] = len(compat_bytes)
    summary["local_ihbn_crc32"] = f"0x{crc:08x}"

    Path("/tmp/pass_v4_summary.json").write_text(json.dumps(summary, indent=2))
    print("\n=== FINAL SUMMARY JSON ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    print(
        f"\nWrote {out_path} ({len(compat_bytes):,} bytes, crc32=0x{crc:08x})",
        flush=True,
    )

