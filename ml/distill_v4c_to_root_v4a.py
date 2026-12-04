#!/usr/bin/env python3
"""IronHeart V4C Teacher -> Rust Layout B Root-V4A Transformer Distillation & Export.

Distills ANY trained V4 teacher checkpoint (e.g. flagship `V4C SuitEquivariantAxialHybrid`
`D=384, h=6, 15.92M params` from `v12_online_train.py`) into a fast, Rust-native Layout B
`PlayBeliefTransformerV4` (`model_kind=4`, `arch_id=0x0001_0006`, `n_reg_tokens=3`) ready for
zero-copy INT8 inference in `src/ml/v4_infer.rs`:

  - `--root-size med`  (default): `D=128, H=4, F=384, Lh=2, Lc=3, utility_hidden=64, pad_mult=8`
    -> `n_reg_tokens=3`, `92` descriptors, `~1.49 MB` `.ihbn`, `~0.77-1.32 ms` on Mac Mini ARM64!
  - `--root-size full`:           `D=256, H=4, F=768, Lh=2, Lc=4, utility_hidden=128, pad_mult=8`
    -> `n_reg_tokens=3`, `107` descriptors, `~6.8 MB` `.ihbn`, `~2.6-4.1 ms` on Mac Mini ARM64!

Distillation features:
  1. Streaming fresh GPU hands: `60%` self-play (`30%` teacher + `30%` `v10`, configurable)
     + `40%` Human-Zoo (`hp_v3` -> `hp_v2` fallback + `EmpiricalHumanPassModel` from
     `human_play_v4_bundle.pt` with temperature & pass perturbations).
  2. Joint 4-head distillation: Policy KL + 149-dim Factored Value KL/NLL + Direct Match-Utility
     MSE (teacher + terminal outcome) + Q♠-weighted Belief KL + Implicit-Diff Sinkhorn Belief loss
     + mild ambiguous-logit L2 regularization.
  3. Exact post-trick-0 `C <-> D` suit-symmetry augmentation so the `V4A` student inherits `V4C`'s
     exact minor-suit equivariance!
  4. H100 short-sequence SDPA optimization (`configure_h100_sdpa_for_short_seq()`), BF16 autocast,
     `torch.compile(dynamic=False)`, fused `AdamW`, and EMA weights for crisp INT8 quantization.
  5. Direct bit-exact export via `export_v4_ihbn.export_v4_transformer_ihbn(...)` with strict
     round-trip CRC-32, alignment, `n_reg_tokens=3`, and descriptor-count verification.

Usage:
  # 1. Local CPU smoke test (2 steps, random V4C -> Root-Med V4A + Layout B verification, <5s):
  uv run --python ml/.venv/bin/python ml/distill_v4c_to_root_v4a.py --smoke-test

  # 2. Modal H100 distillation from trained V4C checkpoint (~90s for 1,200 steps):
  uvx --from modal modal run ml/distill_v4c_to_root_v4a.py \\
      --teacher-ckpt /vol/runs/v12_full_v4c_d384/best_v12.pt \\
      --root-size med --steps 1200 --out-name v4c_d384_to_root_v4a_med
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import tempfile
import time
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from typing import Any

try:
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    _no_grad = torch.no_grad
except ImportError:
    np = None  # type: ignore[assignment]
    torch = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]

    def _no_grad():  # type: ignore[misc]
        def _wrap(fn: Any) -> Any:
            return fn
        return _wrap

ML_DIR = Path(__file__).resolve().parent
REPO_ROOT = ML_DIR.parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

try:
    import modal  # type: ignore[import-not-found]
except ImportError:
    modal = None


# ---------------------------------------------------------------------------
# Root-V4A Student Presets (100% compatible with `src/ml/v4_infer.rs` Layout B)
# ---------------------------------------------------------------------------


ROOT_V4A_PRESETS: dict[str, dict[str, Any]] = {
    # Root-Med: ~1.49 MB INT8 .ihbn, ~0.77-1.32 ms on Apple Silicon NEON (92 descriptors, n_reg=3)
    "med": dict(
        d_model=128,
        n_heads=4,
        d_ff=384,
        n_hist_layers=2,
        n_card_layers=3,
        utility_hidden=64,
        pad_seq_multiple=8,  # => S_c=56, n_reg_tokens=3 (4x4 NEON aligned!)
        qk_norm=True,
        utility_mode="simplex",
        use_tactical_modulation=True,
        dropout=0.0,
    ),
    # Root-Full: ~6.8 MB INT8 .ihbn, ~2.6-4.1 ms on Apple Silicon NEON (107 descriptors, n_reg=3)
    "full": dict(
        d_model=256,
        n_heads=4,
        d_ff=768,
        n_hist_layers=2,
        n_card_layers=4,
        utility_hidden=128,
        pad_seq_multiple=8,  # => S_c=56, n_reg_tokens=3
        qk_norm=True,
        utility_mode="simplex",
        use_tactical_modulation=True,
        dropout=0.0,
    ),
}


def expected_layout_b_descriptors(cfg: Any, *, include_belief_head: bool = True) -> int:
    """Exact expected descriptor count for `export_v4_transformer_ihbn` / `src/ml/v4_infer.rs`."""
    n_reg = max(0, int(cfg.n_global_tokens) - 1)
    n_base = 17 + (1 if n_reg > 0 else 0)
    per_hist = 8 if cfg.qk_norm else 6
    per_card = 15 if cfg.qk_norm else 11
    n_hist = int(cfg.n_hist_layers) * per_hist + 1
    n_card = int(cfg.n_card_layers) * per_card + 1
    n_heads = 2 + 2 + (1 if cfg.use_tactical_modulation else 0) + 1 + 3 + (2 if include_belief_head else 0)
    return n_base + n_hist + n_card + n_heads


def build_root_v4a_student(root_size: str = "med", *, dropout: float = 0.0) -> tuple[nn.Module, dict[str, Any]]:
    from arch_v4_transformer import PlayBeliefTransformerV4, V4TeacherConfig, count_parameters, estimate_teacher_flops

    key = root_size.strip().lower()
    if key not in ROOT_V4A_PRESETS:
        raise ValueError(f"Unknown root_size={root_size!r}; expected one of {sorted(ROOT_V4A_PRESETS)}")
    kw = dict(ROOT_V4A_PRESETS[key])
    kw["dropout"] = float(dropout)
    cfg = V4TeacherConfig(**kw)
    model = PlayBeliefTransformerV4(cfg)
    flops = estimate_teacher_flops(cfg, hist_len=52)
    return model, {
        "root_size": key,
        "class": type(model).__name__,
        "config": asdict(cfg),
        "params": count_parameters(model),
        "n_reg_tokens": int(cfg.n_global_tokens) - 1,
        "expected_descriptors": expected_layout_b_descriptors(cfg, include_belief_head=True),
        "fwd_mflops": float(flops["fwd_mflops"]),
        "train_mflops": float(flops["train_mflops"]),
    }


def _strip_state_dict_prefixes(sd: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        nk = k
        while nk.startswith("_orig_mod.") or nk.startswith("module."):
            if nk.startswith("_orig_mod."):
                nk = nk[len("_orig_mod.") :]
            elif nk.startswith("module."):
                nk = nk[len("module.") :]
        out[nk] = v
    return out


def load_any_v4_teacher(
    ckpt_path: str | Path,
    device: torch.device,
    arch_override: str = "",
) -> tuple[nn.Module, dict[str, Any]]:
    """Load ANY trained V4 teacher checkpoint (`v4a`, `v4b`, `v4c`, any `d_model` / `n_heads` / `pad_seq_multiple`)."""
    from v12_online_train import build_v12_model

    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    arch = arch_override or str(ck.get("arch", ck.get("arch_meta", {}).get("arch", "v4c")))
    arch_meta = ck.get("arch_meta", {})
    cfg_kw = dict(arch_meta.get("config", {})) if isinstance(arch_meta, dict) else {}

    # Always pass saved config overrides so V4C(D=384, h=6, pad_seq_multiple=16) restores identically!
    model, meta = build_v12_model(arch, **cfg_kw)
    sd = _strip_state_dict_prefixes(ck["model"])
    model.load_state_dict(sd, strict=True)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    meta["ckpt_step"] = int(ck.get("step", 0))
    return model, meta


# ---------------------------------------------------------------------------
# Fast Streaming GPU Rollout + Teacher Labeling (60% Self-Play + 40% Human-Zoo)
# ---------------------------------------------------------------------------


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, lr_max: float, lr_min: float) -> float:
    if warmup_steps > 0 and step <= warmup_steps:
        return lr_max * float(step) / float(max(1, warmup_steps))
    prog = min(1.0, max(0.0, float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))))
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))


def _swap_cd_distill_batch(
    inp: Any,
    swap_mask: torch.Tensor,
    t_pol: torch.Tensor,
    t_bel: torch.Tensor,
    owner: torch.Tensor,
    dom_u8: torch.Tensor,
) -> tuple[Any, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact post-trick-0 `C <-> D` suit-isomorphism augmentation on inputs + teacher policy/belief targets."""
    from v12_online_train import _V4SymTables, swap_cd_v4_inputs

    st = _V4SymTables.get(inp.card_bin.device)
    p52 = st.cd_card_52
    new_inp, _, _, new_t_pol, new_own, new_dom = swap_cd_v4_inputs(
        inp,
        swap_mask,
        v10_pol=t_pol,
        owner=owner,
        dom_mask=dom_u8,
    )
    m3 = swap_mask.bool().view(-1, 1, 1)
    new_t_bel = torch.where(m3, t_bel[:, p52, :], t_bel)
    assert new_t_pol is not None and new_own is not None and new_dom is not None
    return new_inp, new_t_pol, new_t_bel, new_own, new_dom


@_no_grad()
def _collect_teacher_labeled_rollout(
    teacher_full: nn.Module,
    teacher_pol: nn.Module | None,
    play_v10: nn.Module,
    pass_self: nn.Module,
    human_play: nn.Module | None,
    human_pass: Any,
    util_table: Any,
    *,
    B: int,
    frac_self: float,
    frac_teacher_self: float,
    plies_per_game: int,
    rules_id: int,
    target_score: int,
    device: torch.device,
    amp_dtype: torch.dtype | None,
    generator: torch.Generator,
    extract_core: Any = None,
) -> dict[str, Any]:
    """Generate fresh streaming GPU hands (60% self-play + 40% Human-Zoo) and label with frozen V4C teacher."""
    from gpu_env import (
        _EnvTables,
        apply_passes_gpu,
        deal_hands_gpu,
        encode_play_obs_gpu,
        legal_mask_gpu,
        outcome_context_gpu,
        sparse_for_rules_id,
        step_gpu,
    )
    from v12_online_train import (
        _IncrementalV4Tracker,
        _choose_passes_with_net,
        concat_v4_inputs,
        normalize_v4_output,
        sample_perturbed_human_passes,
    )

    tb = _EnvTables.get(device)
    p_rid = int(getattr(play_v10, "ihbn_rules_id", rules_id))
    hp_rid = int(getattr(human_play, "ihbn_rules_id", rules_id)) if human_play is not None else rules_id

    n_self = max(1, min(B, int(round(B * frac_self))))
    n_tea = max(0, min(n_self, int(round(B * frac_teacher_self)))) if teacher_pol is not None else 0
    tea_sl = slice(0, n_tea)
    hum_sl = slice(n_self, B)

    pre, pdir, mscores = deal_hands_gpu(B, device, rules_id=rules_id, target_score=target_score, generator=generator)
    passes = _choose_passes_with_net(pass_self, pre, pdir, mscores, target_score, rules_id, explore_eps=0.10)
    if hum_sl.stop > hum_sl.start:
        passes[hum_sl, 1:] = sample_perturbed_human_passes(
            human_pass, pre[hum_sl], pdir[hum_sl], generator=generator
        )[:, 1:]

    state = apply_passes_gpu(pre, pdir, passes, mscores, rules_id=rules_id, target_score=target_score)
    tracker = _IncrementalV4Tracker(B, device, extract_core=extract_core)
    ac_ctx = torch.amp.autocast(device_type=device.type, dtype=amp_dtype) if amp_dtype is not None else nullcontext()

    # Per-game human temperature diversity U(0.65, 1.35) & mild self-play exploration U(0.85, 1.20)
    self_temp = 0.85 + 0.35 * torch.rand((B, 1), device=device, generator=generator)
    hum_temp = (
        0.65 + 0.70 * torch.rand((hum_sl.stop - hum_sl.start, 1), device=device, generator=generator)
        if hum_sl.stop > hum_sl.start
        else None
    )

    # Stratified sampling across tricks 0..11 (48 non-forced plies)
    k_plies = max(1, min(48, int(plies_per_game)))
    chosen_plies = sorted(torch.randperm(48, device=device, generator=generator)[:k_plies].tolist())
    ply_set = set(chosen_plies)

    rec_inp, rec_owner, rec_dom_u8, rec_ti, rec_abs_rel = [], [], [], [], []
    rec_t_pol, rec_t_val, rec_t_u, rec_t_bel = [], [], [], []
    rec_oh, rec_oth, rec_ocw, rec_oqc, rec_oqb = [], [], [], [], []

    for ply in range(52):
        legal = legal_mask_gpu(state)
        d208, s106, tac24, _ = encode_play_obs_gpu(state, seat=None, legal_mask=legal, out_known=True, in_known=True)
        c_sp = s106[:, :52]
        dom_u8 = torch.where((c_sp >= 208) & (c_sp < 572), c_sp - tb.card_dom_base[None, :], 0).to(torch.uint8)

        need_v4_all = ply in ply_set
        need_tea_roll = (n_tea > 0) and (ply < 48)
        v4_all = None
        t_pol_step = None

        if need_v4_all:
            v4_all = tracker.extract_step(state, legal, tac24, dom_u8, out_known=True, in_known=True)
            with ac_ctx:
                t_out = normalize_v4_output(teacher_full(v4_all, policy_only=False))
            t_pol_step = t_out.policy_logits.float()

            actor = state.current_actor
            abs_of_rel = (actor[:, None] + tb.arange4[None, :]) & 3
            my_h = state.hands[state.b_idx, actor]
            unseen = (~my_h) & (~state.played_bool)
            own = torch.where(
                unseen, (((state.card_owner_abs - actor[:, None].to(torch.int8)) & 3) - 1), -1
            ).to(torch.int8)
            octx = outcome_context_gpu(state, seat=None)

            rec_inp.append(v4_all)
            rec_owner.append(own)
            rec_dom_u8.append(dom_u8)
            rec_ti.append(torch.full((B,), ply // 4, device=device, dtype=torch.uint8))
            rec_abs_rel.append(abs_of_rel)
            rec_t_pol.append(t_pol_step)
            rec_t_val.append(t_out.value_logits.float())
            rec_t_u.append(t_out.utility_pred.float())
            rec_t_bel.append(t_out.belief_logits.float())
            rec_oh.append(octx["h"])
            rec_oth.append(octx["table_hearts"])
            rec_ocw.append(octx["candidate_w"])
            rec_oqc.append(octx["queen_completed"])
            rec_oqb.append(octx["queen_bundled"])

        # Action selection: v10 base + teacher cohort (on-policy V4C states) + Human-Zoo cohort
        sp_v10 = sparse_for_rules_id(s106, p_rid, rules_id)
        pol_v10, _ = play_v10(d208, sp_v10, tac24, policy_only=True)
        probs_v10 = F.softmax((pol_v10.float() / self_temp).masked_fill(~legal, -1e9), dim=1)
        act = torch.multinomial(probs_v10, 1, generator=generator).squeeze(1)

        if need_tea_roll:
            if t_pol_step is not None:
                p_tea_logits = t_pol_step[tea_sl]
            else:
                v4_full_tmp = tracker.extract_step(state, legal, tac24, dom_u8, out_known=True, in_known=True)
                from v12_online_train import slice_v4_inputs

                with ac_ctx:
                    assert teacher_pol is not None
                    p_tea_logits = teacher_pol(slice_v4_inputs(v4_full_tmp, tea_sl)).float()
            probs_t = F.softmax((p_tea_logits / self_temp[tea_sl]).masked_fill(~legal[tea_sl], -1e9), dim=1)
            act[tea_sl] = torch.multinomial(probs_t, 1, generator=generator).squeeze(1)

        if hum_sl.stop > hum_sl.start:
            is_opp = state.current_actor[hum_sl] != 0
            if is_opp.any():
                if human_play is not None:
                    sp_hp = sparse_for_rules_id(s106[hum_sl], hp_rid, rules_id)
                    hp_pol, _ = human_play(d208[hum_sl], sp_hp, tac24[hum_sl], policy_only=True)
                else:
                    hp_pol = pol_v10[hum_sl]
                assert hum_temp is not None
                probs_hm = F.softmax((hp_pol.float() / hum_temp).masked_fill(~legal[hum_sl], -1e9), dim=1)
                act_hm = torch.multinomial(probs_hm, 1, generator=generator).squeeze(1)
                act[hum_sl] = torch.where(is_opp, act_hm, act[hum_sl])

        tracker.record_play(state, act, ply)
        step_gpu(state, act)

    term_u_abs = util_table.u01_hand_outcome(
        state.match_scores, state.hand_points, target_score=target_score, rules_id=rules_id
    )
    gt_u = torch.cat([term_u_abs.gather(1, a) for a in rec_abs_rel], dim=0)
    gt_h = torch.cat([state.hearts_taken.gather(1, a) for a in rec_abs_rel], dim=0)
    gt_q = torch.cat([(state.queen_captor.clamp(0, 3) - a[:, 0]) & 3 for a in rec_abs_rel], dim=0)

    return {
        "inp": concat_v4_inputs(rec_inp),
        "owner": torch.cat(rec_owner, dim=0),
        "dom_u8": torch.cat(rec_dom_u8, dim=0),
        "trick_idx": torch.cat(rec_ti, dim=0),
        "t_pol": torch.cat(rec_t_pol, dim=0),
        "t_val": torch.cat(rec_t_val, dim=0),
        "t_u": torch.cat(rec_t_u, dim=0),
        "t_bel": torch.cat(rec_t_bel, dim=0),
        "gt_u": gt_u,
        "gt_h": gt_h,
        "gt_q": gt_q,
        "octx_h": torch.cat(rec_oh, dim=0),
        "octx_th": torch.cat(rec_oth, dim=0),
        "octx_cw": torch.cat(rec_ocw, dim=0),
        "octx_qc": torch.cat(rec_oqc, dim=0),
        "octx_qb": torch.cat(rec_oqb, dim=0),
    }


@_no_grad()
def _eval_teacher_student_agreement(
    teacher: nn.Module,
    student: nn.Module,
    val_inp: Any,
    amp_dtype: torch.dtype | None,
    chunk: int = 1024,
) -> dict[str, float]:
    """Measure policy top-1 agreement, policy KL, utility RMSE, and belief KL vs teacher on validation states."""
    from arch_v4_transformer import DistillationLossV4
    from v12_online_train import normalize_v4_output, slice_v4_inputs

    teacher.eval()
    student.eval()
    N = val_inp.card_bin.shape[0]
    dev = val_inp.card_bin.device
    ac_ctx = torch.amp.autocast(device_type=dev.type, dtype=amp_dtype) if amp_dtype is not None else nullcontext()

    agree_n = 0.0
    multi_n = 0.0
    pol_kl_sum = 0.0
    u_se_sum = 0.0
    bel_kl_sum = 0.0
    bel_cnt = 0.0

    for s in range(0, N, chunk):
        sl = slice(s, min(N, s + chunk))
        sub = slice_v4_inputs(val_inp, sl)
        with ac_ctx:
            to = normalize_v4_output(teacher(sub, policy_only=False))
            so = normalize_v4_output(student(sub, policy_only=False))
        legal = sub.legal_mask
        multi = legal.sum(dim=1) >= 2
        if multi.any():
            t_top = to.policy_logits.float().masked_fill(~legal, -1e9).argmax(dim=1)
            s_top = so.policy_logits.float().masked_fill(~legal, -1e9).argmax(dim=1)
            agree_n += float((t_top[multi] == s_top[multi]).sum().item())
            multi_n += float(multi.sum().item())
            pol_kl_sum += float(
                DistillationLossV4.masked_kl_divergence(
                    so.policy_logits.float()[multi], to.policy_logits.float()[multi], legal[multi]
                ).sum().item()
            )
        u_se_sum += float((so.utility_pred.float() - to.utility_pred.float()).square().mean(dim=1).sum().item())
        dom_b = sub.domain_mask.bool()
        unc = dom_b.sum(dim=-1) >= 2
        if unc.any():
            bkl = DistillationLossV4.masked_kl_divergence(
                so.belief_logits.float(), to.belief_logits.float(), dom_b
            )
            bel_kl_sum += float((bkl * unc.float()).sum().item())
            bel_cnt += float(unc.float().sum().item())

    return {
        "policy_top1_agree": round(agree_n / max(1.0, multi_n), 4),
        "policy_kl": round(pol_kl_sum / max(1.0, multi_n), 5),
        "util_rmse_vs_teacher": round(math.sqrt(u_se_sum / max(1.0, float(N))), 5),
        "belief_kl": round(bel_kl_sum / max(1.0, bel_cnt), 5),
    }


# ---------------------------------------------------------------------------
# Core Distillation & Layout B Export Runner
# ---------------------------------------------------------------------------


def distill_v4c_to_root_v4a(
    teacher_ckpt: str | Path,
    out_dir: str | Path,
    *,
    root_size: str = "med",
    arch_override: str = "",
    steps: int = 1200,
    rollout_games: int = 2048,
    plies_per_game: int = 16,
    minibatch_size: int = 2048,
    lr: float = 1e-3,
    lr_min: float = 3e-5,
    weight_decay: float = 1e-2,
    ema_decay: float = 0.995,
    frac_self: float = 0.60,
    frac_teacher_self: float = 0.30,
    cd_symmetry_aug: bool = True,
    belief_logit_l2: float = 1e-4,
    eval_every: int = 200,
    self_val_games: int = 128,
    rules_id: int = 3,
    target_score: int = 75,
    models_dir: str | Path = REPO_ROOT / "models",
    core_dir: str | Path = REPO_ROOT / "src" / "core",
    self_play_pass_ckpt: str = "",
    playok_jsonl: str = "",
    human_play_path: str = "",
    human_bundle_path: str = "",
    compile_models: bool = True,
    device_str: str = "cuda",
    seed: int = 42,
) -> dict[str, Any]:
    """Distill a trained V4C (or V4A/V4B) teacher into a Rust Layout B `PlayBeliefTransformerV4`."""
    from arch_v4_transformer import (
        DistillationLossV4,
        configure_h100_sdpa_for_short_seq,
    )
    from export_v4_ihbn import (
        ARCH_ID_PLAY_V4_TRANSFORMER,
        MODEL_KIND_PLAY_TRANSFORMER,
        export_v4_transformer_ihbn,
        read_ihbn_v4,
    )
    from gpu_belief_dp import QS_INDEX
    from gpu_models import ValueLossGPU, frozen_ihbn
    from gpu_utility import GPUUtilityTable
    from v12_online_train import (
        V12Config,
        _FastImplicitSinkhornLoss,
        _PolicyOnlyWrapper,
        _unwrap_model,
        build_selfplay_val_set,
        evaluate_v12_model,
        load_strict_playok_splits,
        slice_v4_inputs,
    )

    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device(device_str if (device_str != "cuda" or torch.cuda.is_available()) else "cpu")
    if device.type == "cuda":
        torch.cuda.manual_seed(seed)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        configure_h100_sdpa_for_short_seq()

    amp_dtype = torch.bfloat16 if device.type == "cuda" else None
    ac_ctx = torch.amp.autocast(device_type=device.type, dtype=amp_dtype) if amp_dtype is not None else nullcontext()
    gen = torch.Generator(device=device).manual_seed(seed)

    out_p = Path(out_dir)
    out_p.mkdir(parents=True, exist_ok=True)
    mdir = Path(models_dir)

    # 1. Load frozen V4C teacher & build target Rust Layout B V4A student
    teacher, teacher_meta = load_any_v4_teacher(teacher_ckpt, device, arch_override=arch_override)
    student, student_meta = build_root_v4a_student(root_size=root_size, dropout=0.0)
    student = student.to(device)
    ema_student = copy.deepcopy(student).to(device).eval()
    for p in ema_student.parameters():
        p.requires_grad_(False)

    print(
        f"[distill-root-v4a] device={device} | teacher={teacher_meta['class']} ({teacher_meta['params']:,} params) "
        f"-> student=Root-{root_size} V4A ({student_meta['params']:,} params, n_reg={student_meta['n_reg_tokens']}, "
        f"expected_descs={student_meta['expected_descriptors']}) | steps={steps} B_roll={rollout_games} mb={minibatch_size}",
        flush=True,
    )

    # 2. Load environment assets & strictly disjoint PlayOK val split
    util_table = GPUUtilityTable(core_dir).to(device)
    play_v10 = frozen_ihbn((mdir / "play.ihbn").read_bytes(), device)
    pass_path = (
        Path(self_play_pass_ckpt)
        if (self_play_pass_ckpt and Path(self_play_pass_ckpt).is_file())
        else (mdir / "pass.ihbn")
    )
    pass_self = frozen_ihbn(pass_path.read_bytes(), device)
    human_play = (
        frozen_ihbn(Path(human_play_path).read_bytes(), device)
        if (human_play_path and Path(human_play_path).is_file())
        else None
    )

    v12_cfg = V12Config(
        playok_jsonl=playok_jsonl,
        human_bundle_path=human_bundle_path,
        models_dir=str(mdir),
        core_dir=str(core_dir),
    )
    _, playok_val, human_pass, playok_info = load_strict_playok_splits(v12_cfg, util_table, device)

    self_val = (
        build_selfplay_val_set(
            play_v10,
            pass_self,
            human_pass,
            util_table,
            device,
            n_games=self_val_games,
            rules_id=rules_id,
            target_score=target_score,
            seed=seed + 5555,
        )
        if self_val_games > 0
        else None
    )

    # Record Teacher baseline on validation sets before distillation
    teacher_eval = None
    if self_val is not None:
        teacher_eval = evaluate_v12_model(teacher, self_val, playok_val, amp_dtype=amp_dtype)
        print(f"[distill-root-v4a] Teacher eval: {json.dumps(teacher_eval)}", flush=True)

    # 3. Compile hot paths on CUDA
    from v12_online_train import _extract_v4_step_core

    train_student: nn.Module = student
    teacher_full_run: nn.Module = teacher
    teacher_pol_run: nn.Module | None = _PolicyOnlyWrapper(teacher) if frac_teacher_self > 0.0 else None
    val_loss_fn: nn.Module = ValueLossGPU().to(device)
    extract_core_run: Any = _extract_v4_step_core
    sinkhorn_fn = _FastImplicitSinkhornLoss(device, compile_fn=(compile_models and device.type == "cuda"), qs_weight=3.0, brier_weight=1.0)

    if compile_models and device.type == "cuda":
        try:
            train_student = torch.compile(student, dynamic=False)
            teacher_full_run = torch.compile(teacher, dynamic=False)
            if teacher_pol_run is not None:
                teacher_pol_run = torch.compile(teacher_pol_run, dynamic=False)
            val_loss_fn = torch.compile(val_loss_fn, dynamic=False)
            extract_core_run = torch.compile(_extract_v4_step_core, dynamic=False)
        except Exception as exc:
            print(f"[distill-root-v4a] torch.compile fallback to eager: {exc}", flush=True)

    opt_kw: dict[str, Any] = {"lr": lr, "weight_decay": weight_decay}
    if device.type == "cuda":
        opt_kw["fused"] = True
    opt = torch.optim.AdamW(student.parameters(), **opt_kw)

    src_params = [p.detach() for p in student.parameters()]
    ema_params = list(ema_student.parameters())
    qs_weight_vec = torch.ones((1, 52), device=device, dtype=torch.float32)
    qs_weight_vec[0, QS_INDEX] = 3.0

    # 4. Streaming distillation loop
    warmup_steps = max(1, min(100, steps // 10))
    buf: dict[str, Any] | None = None
    perm: torch.Tensor | None = None
    cursor = 0
    n_rollouts = 0
    best_val_score = float("inf")
    best_state_dict: dict[str, torch.Tensor] | None = None
    eval_history: list[dict[str, Any]] = []

    for step in range(1, steps + 1):
        cur_lr = _cosine_lr(step, steps, warmup_steps, lr, lr_min)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        if buf is None or perm is None or cursor + minibatch_size > buf["owner"].shape[0]:
            buf = _collect_teacher_labeled_rollout(
                teacher_full_run,
                teacher_pol_run,
                play_v10,
                pass_self,
                human_play,
                human_pass,
                util_table,
                B=rollout_games,
                frac_self=frac_self,
                frac_teacher_self=frac_teacher_self,
                plies_per_game=plies_per_game,
                rules_id=rules_id,
                target_score=target_score,
                device=device,
                amp_dtype=amp_dtype,
                generator=gen,
                extract_core=extract_core_run,
            )
            perm = torch.randperm(buf["owner"].shape[0], device=device, generator=gen)
            cursor = 0
            n_rollouts += 1

        idx = perm[cursor : cursor + minibatch_size]
        cursor += minibatch_size

        mb_inp = slice_v4_inputs(buf["inp"], idx)
        mb_own = buf["owner"][idx]
        mb_dom = buf["dom_u8"][idx]
        mb_ti = buf["trick_idx"][idx]
        mb_t_pol = buf["t_pol"][idx]
        mb_t_val = buf["t_val"][idx]
        mb_t_u = buf["t_u"][idx]
        mb_t_bel = buf["t_bel"][idx]
        mb_gt_u = buf["gt_u"][idx]
        mb_gt_h = buf["gt_h"][idx]
        mb_gt_q = buf["gt_q"][idx]
        mb_oh = buf["octx_h"][idx]
        mb_oth = buf["octx_th"][idx]
        mb_ocw = buf["octx_cw"][idx]
        mb_oqc = buf["octx_qc"][idx]
        mb_oqb = buf["octx_qb"][idx]

        # Exact post-trick-0 C <-> D symmetry augmentation transfers V4C's equivariance into V4A!
        if cd_symmetry_aug:
            swap_mask = (mb_ti > 0) & (torch.rand((mb_ti.shape[0],), device=device, generator=gen) < 0.5)
            mb_inp, mb_t_pol, mb_t_bel, mb_own, mb_dom = _swap_cd_distill_batch(
                mb_inp, swap_mask, mb_t_pol, mb_t_bel, mb_own, mb_dom
            )

        opt.zero_grad(set_to_none=True)
        train_student.train()

        with ac_ctx:
            s_out = train_student(mb_inp, policy_only=False)

        # (a) Policy KL vs V4C teacher
        s_pol = s_out.policy_logits.float()
        multi_legal = mb_inp.legal_mask.sum(dim=1) >= 2
        if multi_legal.any():
            loss_pol = DistillationLossV4.masked_kl_divergence(
                s_pol[multi_legal], mb_t_pol[multi_legal], mb_inp.legal_mask[multi_legal]
            ).mean()
        else:
            loss_pol = s_pol.sum() * 0.0

        # (b) 149-dim Factored Value KL + GT Outcome NLL
        s_val = s_out.value_logits.float()
        cls_m = torch.ones((s_val.shape[0], 5), device=device, dtype=torch.bool)
        cmp_m = torch.ones((s_val.shape[0], 144), device=device, dtype=torch.bool)
        loss_val_kl = (
            DistillationLossV4.masked_kl_divergence(s_val[:, :5], mb_t_val[:, :5], cls_m)
            + DistillationLossV4.masked_kl_divergence(s_val[:, 5:], mb_t_val[:, 5:], cmp_m)
        ).mean()
        loss_val_nll = val_loss_fn(s_val, mb_oh, mb_oth, mb_ocw, mb_oqc, mb_oqb, mb_gt_h, mb_gt_q).mean()

        # (c) Direct Match-Utility MSE (75% teacher soft target + 25% terminal outcome)
        s_u = s_out.utility_pred.float()
        loss_util = 0.75 * F.mse_loss(s_u, mb_t_u) + 0.25 * F.mse_loss(s_u, mb_gt_u)

        # (d) Belief KL (Q♠-weighted on ambiguous cards) + Capacity-Calibrated Implicit Sinkhorn + Logit L2
        s_bel = s_out.belief_logits.float()
        dom_b = mb_inp.domain_mask.bool()
        unc = dom_b.sum(dim=-1) >= 2
        w_unc = unc.float() * qs_weight_vec
        b_kl_cell = DistillationLossV4.masked_kl_divergence(s_bel, mb_t_bel, dom_b)
        loss_bel_kl = (b_kl_cell * w_unc).sum() / w_unc.sum().clamp_min(1.0)
        loss_bel_sk, _, _ = sinkhorn_fn(s_bel.reshape(-1, 156), mb_own, mb_dom)
        if belief_logit_l2 > 0.0:
            bel_l2 = (s_bel.square().mean(dim=-1) * unc.float()).sum() / unc.float().sum().clamp_min(1.0)
        else:
            bel_l2 = s_bel.sum() * 0.0

        loss = (
            1.0 * loss_pol
            + 0.50 * loss_val_kl
            + 0.20 * loss_val_nll
            + 15.0 * loss_util
            + 1.50 * loss_bel_kl
            + 0.50 * loss_bel_sk
            + float(belief_logit_l2) * bel_l2
        )

        loss.backward()
        torch.nn.utils.clip_grad_norm_(student.parameters(), 1.0)
        opt.step()

        # Continuous EMA weight update for smoother INT8 quantization
        eff_decay = min(ema_decay, 1.0 - 1.0 / float(step + 5))
        with torch.no_grad():
            torch._foreach_lerp_(ema_params, src_params, 1.0 - eff_decay)

        if step == 1 or step % max(1, eval_every // 2) == 0 or step == steps:
            elapsed = time.perf_counter() - t0
            print(
                f"[distill step {step:4d}/{steps}] lr={cur_lr:.2e} tot={loss.item():.4f} "
                f"pol_kl={loss_pol.item():.4f} val_kl={loss_val_kl.item():.4f} "
                f"u_mse={loss_util.item():.5f} bel_kl={loss_bel_kl.item():.4f} "
                f"bel_sk={loss_bel_sk.item():.4f} rollouts={n_rollouts} t={elapsed:.1f}s",
                flush=True,
            )

        if self_val is not None and (step % max(1, eval_every) == 0 or step == steps):
            ev = evaluate_v12_model(ema_student, self_val, playok_val, amp_dtype=amp_dtype)
            agree = _eval_teacher_student_agreement(teacher, ema_student, self_val["inp"], amp_dtype=amp_dtype)
            ev["step"] = step
            ev["vs_teacher"] = agree
            eval_history.append(ev)
            # Composite checkpoint selection score (prefer Wild if available, else self-play)
            if "playok_val" in ev:
                sel = float(ev["playok_val"]["dp_nll"]) + 0.5 * float(ev["self_val"]["dp_nll"]) + 5.0 * float(ev["self_val"]["util_mse"])
            else:
                sel = float(ev["self_val"]["dp_nll"]) + 5.0 * float(ev["self_val"]["util_mse"])
            if sel < best_val_score:
                best_val_score = sel
                best_state_dict = {k: v.detach().cpu().clone() for k, v in ema_student.state_dict().items()}
            print(f"[distill eval step={step:4d}] {json.dumps(ev)}", flush=True)

    # 5. Load best EMA weights (or final EMA if self_val_games==0) & export bit-exact Rust Layout B `.ihbn`
    export_model = copy.deepcopy(_unwrap_model(ema_student)).cpu().eval()
    if best_state_dict is not None:
        export_model.load_state_dict(best_state_dict, strict=True)

    ihbn_bytes, manifest = export_v4_transformer_ihbn(
        export_model, rules_id=rules_id, include_belief_head=True
    )
    parsed = read_ihbn_v4(ihbn_bytes)
    assert parsed["model_kind"] == MODEL_KIND_PLAY_TRANSFORMER
    assert parsed["arch_id"] == ARCH_ID_PLAY_V4_TRANSFORMER
    assert len(parsed["descriptors"]) == student_meta["expected_descriptors"], (
        f"Layout B descriptor mismatch: got {len(parsed['descriptors'])}, expected {student_meta['expected_descriptors']}"
    )
    assert int(parsed["descriptors"][0]["words"][12]) == 3, (
        f"Expected n_reg_tokens=3 in meta_u32[12], got {int(parsed['descriptors'][0]['words'][12])}"
    )

    ihbn_name = f"root_v4a_{root_size}.ihbn"
    ihbn_path = out_p / ihbn_name
    ihbn_path.write_bytes(ihbn_bytes)
    # Also write canonical `teacher_v4.ihbn` symlink/copy name for drop-in tooling parity
    (out_p / "teacher_v4.ihbn").write_bytes(ihbn_bytes)
    (out_p / f"root_v4a_{root_size}_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Save PyTorch checkpoint of distilled Root-V4A too (for optional downstream fine-tuning/analysis)
    pt_path = out_p / f"root_v4a_{root_size}.pt"
    torch.save(
        {
            "arch": "v4a",
            "arch_meta": student_meta,
            "model": export_model.state_dict(),
            "teacher_ckpt": str(teacher_ckpt),
            "teacher_meta": teacher_meta,
            "steps": steps,
        },
        pt_path,
    )

    summary = {
        "teacher_ckpt": str(teacher_ckpt),
        "teacher_meta": teacher_meta,
        "student_meta": student_meta,
        "distill_cfg": {
            "root_size": root_size,
            "steps": steps,
            "rollout_games": rollout_games,
            "plies_per_game": plies_per_game,
            "minibatch_size": minibatch_size,
            "lr": lr,
            "lr_min": lr_min,
            "ema_decay": ema_decay,
            "frac_self": frac_self,
            "frac_teacher_self": frac_teacher_self,
            "cd_symmetry_aug": cd_symmetry_aug,
            "belief_logit_l2": belief_logit_l2,
            "n_rollouts": n_rollouts,
            "human_play_path": human_play_path or "NONE",
            "human_bundle_path": human_bundle_path or "NONE",
            "self_play_pass_ckpt": str(pass_path),
            "playok_info": playok_info,
        },
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "teacher_eval": teacher_eval,
        "final_eval": eval_history[-1] if eval_history else None,
        "eval_history": eval_history,
        "export": {
            "ihbn_path": str(ihbn_path),
            "teacher_v4_ihbn_path": str(out_p / "teacher_v4.ihbn"),
            "pt_path": str(pt_path),
            "file_bytes": len(ihbn_bytes),
            "file_mb": round(len(ihbn_bytes) / (1024.0 * 1024.0), 3),
            "model_kind": int(parsed["model_kind"]),
            "arch_id": f"0x{parsed['arch_id']:08x}",
            "num_descriptors": len(parsed["descriptors"]),
            "n_reg_tokens": int(parsed["descriptors"][0]["words"][12]),
            "manifest": manifest,
        },
    }
    (out_p / "distill_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(
        f"[distill-root-v4a] DONE in {summary['elapsed_sec']:.1f}s | exported {ihbn_path} "
        f"({summary['export']['file_mb']:.2f} MB, {summary['export']['num_descriptors']} descs, "
        f"n_reg={summary['export']['n_reg_tokens']}, arch_id={summary['export']['arch_id']})",
        flush=True,
    )
    return summary


def run_cpu_smoke_test(root_size: str = "med") -> dict[str, Any]:
    """Fast local CPU smoke test (<5s): random V4C teacher -> 2-step Root-V4A distillation -> Layout B `.ihbn`."""
    from v12_online_train import build_v12_model

    torch.manual_seed(7)
    with tempfile.TemporaryDirectory(prefix="ironheart_v4c_distill_smoke_") as tmpdir:
        tmp = Path(tmpdir)
        # Build a tiny V4C teacher checkpoint in exact `v12_online_train.py` format
        t_model, t_meta = build_v12_model("v4c", d_model=128, n_heads=2, pad_seq_multiple=16, dropout=0.08)
        ckpt_p = tmp / "best_v12.pt"
        torch.save({"arch": "v4c", "arch_meta": t_meta, "model": t_model.state_dict(), "step": 100}, ckpt_p)

        out_dir = tmp / "export"
        summary = distill_v4c_to_root_v4a(
            ckpt_p,
            out_dir,
            root_size=root_size,
            steps=2,
            rollout_games=4,
            plies_per_game=4,
            minibatch_size=8,
            lr=1e-3,
            frac_self=0.60,
            frac_teacher_self=0.30,
            eval_every=2,
            self_val_games=2,
            compile_models=False,
            device_str="cpu",
            seed=7,
        )
        exp = summary["export"]
        assert exp["model_kind"] == 4
        assert exp["arch_id"] == "0x00010006"
        assert exp["n_reg_tokens"] == 3
        expected_desc = 92 if root_size == "med" else 107
        assert exp["num_descriptors"] == expected_desc
        assert Path(exp["ihbn_path"]).is_file()
        assert Path(exp["teacher_v4_ihbn_path"]).is_file()
        return summary


# ---------------------------------------------------------------------------
# Modal H100 Launcher (Zero-Rebuild Modal 1.x Caching, Volume `ironheart-v7-gpu`)
# ---------------------------------------------------------------------------


if modal is not None:
    MODELS_LOCAL = REPO_ROOT / "models"
    app = modal.App("ironheart-v4c-distill-root")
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

    def _resolve_vol_paths(
        playok_jsonl: str,
        self_play_pass_ckpt: str,
        human_play_path: str,
        human_bundle_path: str,
    ) -> tuple[str, str, str, str]:
        if not playok_jsonl:
            for cand in ("/vol/data/live_hands_all.jsonl", "/vol/data/playok_clean.jsonl"):
                if Path(cand).is_file():
                    playok_jsonl = cand
                    break
        if not self_play_pass_ckpt:
            for cand in ("/vol/v12/pass_v12_compat.ihbn",):
                if Path(cand).is_file():
                    self_play_pass_ckpt = cand
                    break
        if not human_play_path:
            for cand in (
                "/vol/data/human_meta_play_v3.ihbn",
                "/vol/runs/v12_human_play_v3/human_meta_play/human_meta_play.ihbn",
                "/vol/runs/v12_human_play/human_meta_play/human_meta_play.ihbn",
                "/vol/data/human_meta_play_v2.ihbn",
                "/vol/runs/v11_human_meta_r2/human_meta_play/human_meta_play.ihbn",
                "/vol/runs/v11_human_meta/human_meta_play/human_meta_play.ihbn",
            ):
                if Path(cand).is_file():
                    human_play_path = cand
                    break
        if not human_bundle_path:
            for cand in ("/vol/data/human_play_v4_bundle.pt", "/vol/data/playok_human_meta.pt"):
                if Path(cand).is_file():
                    human_bundle_path = cand
                    break
        return playok_jsonl, self_play_pass_ckpt, human_play_path, human_bundle_path

    @app.function(
        image=image,
        gpu="H100",
        timeout=3600,
        volumes={"/vol": vol},
    )
    def run_distill_h100(
        teacher_ckpt: str,
        out_name: str = "v4c_to_root_v4a_med",
        root_size: str = "med",
        arch_override: str = "",
        steps: int = 1200,
        rollout_games: int = 2048,
        plies_per_game: int = 16,
        minibatch_size: int = 2048,
        lr: float = 1e-3,
        lr_min: float = 3e-5,
        ema_decay: float = 0.995,
        frac_self: float = 0.60,
        frac_teacher_self: float = 0.30,
        eval_every: int = 200,
        playok_jsonl: str = "",
        self_play_pass_ckpt: str = "",
        human_play_path: str = "",
        human_bundle_path: str = "",
        seed: int = 42,
    ) -> dict[str, Any]:
        sys.path.insert(0, "/app/ml")
        vol.reload()
        if not Path(teacher_ckpt).is_file():
            raise FileNotFoundError(f"Teacher checkpoint not found on /vol: {teacher_ckpt}")

        r_jsonl, r_pass, r_hp, r_bundle = _resolve_vol_paths(
            playok_jsonl, self_play_pass_ckpt, human_play_path, human_bundle_path
        )
        out_dir = Path("/vol/v12/root_distill") / out_name
        summary = distill_v4c_to_root_v4a(
            teacher_ckpt=teacher_ckpt,
            out_dir=out_dir,
            root_size=root_size,
            arch_override=arch_override,
            steps=steps,
            rollout_games=rollout_games,
            plies_per_game=plies_per_game,
            minibatch_size=minibatch_size,
            lr=lr,
            lr_min=lr_min,
            ema_decay=ema_decay,
            frac_self=frac_self,
            frac_teacher_self=frac_teacher_self,
            eval_every=eval_every,
            models_dir="/app/models",
            core_dir="/app/src/core",
            self_play_pass_ckpt=r_pass,
            playok_jsonl=r_jsonl,
            human_play_path=r_hp,
            human_bundle_path=r_bundle,
            compile_models=True,
            device_str="cuda",
            seed=seed,
        )
        vol.commit()
        return summary

    @app.local_entrypoint()
    def modal_main(
        teacher_ckpt: str = "/vol/v12/v12_full_v4c_d384/best_v12.pt",
        out_name: str = "",
        root_size: str = "med",
        arch_override: str = "",
        steps: int = 1200,
        rollout_games: int = 2048,
        plies_per_game: int = 16,
        minibatch_size: int = 2048,
        lr: float = 1e-3,
        lr_min: float = 3e-5,
        ema_decay: float = 0.995,
        frac_self: float = 0.60,
        frac_teacher_self: float = 0.30,
        eval_every: int = 200,
        playok_jsonl: str = "",
        self_play_pass_ckpt: str = "",
        human_play_path: str = "",
        human_bundle_path: str = "",
        seed: int = 42,
    ) -> None:
        resolved_out = out_name or f"v4c_to_root_v4a_{root_size}"
        res = run_distill_h100.remote(
            teacher_ckpt=teacher_ckpt,
            out_name=resolved_out,
            root_size=root_size,
            arch_override=arch_override,
            steps=steps,
            rollout_games=rollout_games,
            plies_per_game=plies_per_game,
            minibatch_size=minibatch_size,
            lr=lr,
            lr_min=lr_min,
            ema_decay=ema_decay,
            frac_self=frac_self,
            frac_teacher_self=frac_teacher_self,
            eval_every=eval_every,
            playok_jsonl=playok_jsonl,
            self_play_pass_ckpt=self_play_pass_ckpt,
            human_play_path=human_play_path,
            human_bundle_path=human_bundle_path,
            seed=seed,
        )
        print(json.dumps(res, indent=2))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Distill V4C Teacher -> Rust Layout B Root-V4A `.ihbn`")
    ap.add_argument("--smoke-test", action="store_true", help="Run fast local CPU 2-step V4C->Root-V4A smoke test")
    ap.add_argument("--teacher-ckpt", default="", help="Path to trained V4C/V4A/V4B checkpoint (`best_v12.pt`)")
    ap.add_argument("--arch", default="", help="Optional teacher arch override")
    ap.add_argument("--root-size", choices=("med", "full"), default="med")
    ap.add_argument("--out-dir", default="ml/checkpoints/root_v4a_distill")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--rollout-games", type=int, default=2048)
    ap.add_argument("--plies-per-game", type=int, default=16)
    ap.add_argument("--minibatch-size", type=int, default=2048)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-min", type=float, default=3e-5)
    ap.add_argument("--ema-decay", type=float, default=0.995)
    ap.add_argument("--frac-self", type=float, default=0.60)
    ap.add_argument("--frac-teacher-self", type=float, default=0.30)
    ap.add_argument("--eval-every", type=int, default=200)
    ap.add_argument("--models-dir", default=str(REPO_ROOT / "models"))
    ap.add_argument("--core-dir", default=str(REPO_ROOT / "src" / "core"))
    ap.add_argument("--self-play-pass-ckpt", default="")
    ap.add_argument("--playok-jsonl", default="")
    ap.add_argument("--human-play-path", default="")
    ap.add_argument("--human-bundle-path", default="")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    if args.smoke_test:
        res = run_cpu_smoke_test(root_size=args.root_size)
        print(json.dumps(res["export"], indent=2))
        return 0

    if not args.teacher_ckpt:
        ap.error("--teacher-ckpt is required unless --smoke-test is set")

    res = distill_v4c_to_root_v4a(
        teacher_ckpt=args.teacher_ckpt,
        out_dir=args.out_dir,
        root_size=args.root_size,
        arch_override=args.arch,
        steps=args.steps,
        rollout_games=args.rollout_games,
        plies_per_game=args.plies_per_game,
        minibatch_size=args.minibatch_size,
        lr=args.lr,
        lr_min=args.lr_min,
        ema_decay=args.ema_decay,
        frac_self=args.frac_self,
        frac_teacher_self=args.frac_teacher_self,
        eval_every=args.eval_every,
        models_dir=args.models_dir,
        core_dir=args.core_dir,
        self_play_pass_ckpt=args.self_play_pass_ckpt,
        playok_jsonl=args.playok_jsonl,
        human_play_path=args.human_play_path,
        human_bundle_path=args.human_bundle_path,
        compile_models=not args.no_compile,
        device_str=args.device,
        seed=args.seed,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
