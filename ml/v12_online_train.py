#!/usr/bin/env python3
"""IronHeart v12 Online GPU Self-Play + Human-Meta Opponent Zoo Training Engine.

Designed to scale cleanly from 1x H100 to multi-H100 / B200 via `torch.distributed` (DDP):
  1. Pluggable Architecture Factory:
     - Built-in `v4a` (`PlayBeliefTransformerV4`: small / base / large / xl presets)
     - Dynamic plugin discovery for any challenger class in `ml/arch_v4_variants.py`
     - BF16 autocast, `torch.compile`, fused `AdamW`, and DDP (`torchrun`) ready
  2. Fast On-GPU Environment + Human-Meta Opponent Zoo (`ml/gpu_env.py`):
     - Self-play cohort (current learning policy on all 4 seats)
     - Historical League / Fictitious Self-Play pool (ring buffer of frozen checkpoints)
     - Diverse Human-Meta Opponent Zoo (`HumanPlayNet` + `EmpiricalHumanPassModel` with
       pass-style & play-temperature perturbations)
     - Champion (`v10`) + Expert ShootMoon/StopMoon Heuristic Exploiter cohort
  3. Joint Multi-Task + On-Policy Advantage & Anchor-Regularized Targets:
     - Differentiable Sinkhorn + Exact-DP capacity-constrained Belief loss (`ml/gpu_belief_dp.py`)
       + explicit Q♠-owner & 5-class Moon-threat auxiliary losses
     - On-policy GAE/PPO policy loss (with training-only 528-dim PerfectDou `OracleCriticGPU`)
       + R-NaD / anchor KL regularization + annealable `v10` teacher distillation
     - Zero-leakage Direct Match-Utility (WTA) MSE + 149-dim Factored Outcome NLL
     - Real PlayOK human replay buffer blend (STRICTLY `--split train` ONLY; zero overlap
       with the 114-hand `--split val` benchmark!)
     - Exact post-trick-0 `C<->D` suit-symmetry augmentation on `V4TeacherInputs`
  4. Built-in Live Eval Hook:
     - Held-out self-play validation (Exact-DP Belief NLL, Q♠ Brier/Top-1, Direct Utility MSE)
     - Strictly unseen PlayOK `--split val` human hands (`114` hands: Exact-DP NLL, Q♠ Brier,
       Q♠ Top-1 Acc, Direct Utility MSE) side-by-side against shipped `v10` baselines!
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import hashlib
import importlib
import json
import math
import os
import sys
import threading
import time
from collections import deque
from contextlib import nullcontext
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

ML_DIR = Path(__file__).resolve().parent
REPO_ROOT = ML_DIR.parent
if str(ML_DIR) not in sys.path:
    sys.path.insert(0, str(ML_DIR))

from arch_v4_transformer import (  # noqa: E402
    DistillationLossV4,
    PlayBeliefTransformerV4,
    V4ModelOutput,
    V4TeacherConfig,
    V4TeacherInputs,
    build_student_score_ctx,
    configure_h100_sdpa_for_short_seq,
    count_parameters,
    estimate_teacher_flops,
    extract_v4_teacher_inputs_from_state,
    mask_belief_logits,
    mask_policy_logits,
)
from gpu_belief_dp import (  # noqa: E402
    QS_INDEX,
    _NEG,
    _allowed_from_dom,
    _free_and_caps,
    _solve_3x3,
    exact_dp_belief_loss_gpu,
    sinkhorn_belief_loss_gpu,
    sinkhorn_marginals,
)
from gpu_env import (  # noqa: E402
    ORACLE_DIM,
    PLAY_BAG_ROWS,
    TWO_CLUBS_INDEX,
    GPUHeartsState,
    _EnvTables,
    _encode_rollout_step_core,
    _heuristic_play_core,
    _step_core,
    apply_passes_gpu,
    deal_hands_gpu,
    encode_pass_obs_gpu,
    encode_play_obs_gpu,
    encode_rollout_step_gpu,
    heuristic_pass_gpu,
    heuristic_play_gpu,
    human_meta_pass_gpu,
    legal_mask_gpu,
    oracle_pass_features,
    outcome_context_gpu,
    pack_tactical_bits_core,
    precompute_oracle_hand_baselines,
    sample_mixed_target_scores_gpu,
    sparse_for_rules_id,
    step_gpu,
    unpack_tactical_bits_gpu,
)
from gpu_models import (  # noqa: E402
    ORACLE_COHORT_DIM,
    OracleCriticGPU,
    ValueLossGPU,
    frozen_ihbn,
    value_head_expected_u01_gpu,
)
from gpu_utility import GPUUtilityTable  # noqa: E402
from human_meta import (  # noqa: E402
    EmpiricalHumanPassModel,
    fit_empirical_human_pass_model,
)
from playok_wild_eval import (  # noqa: E402
    PASS_DIR_TO_INT,
    RECIP_REL_OF_DIR,
    CleanPlayOKHand,
    HumanPassSample,
    build_playok_batch_state,
    load_clean_playok_hands,
    parse_card,
)
from v13_league_zoo import (  # noqa: E402
    AuxHandValueHeads,
    GPUHumanCloneZoo,
    PFSPPoolTracker,
    SeatLayout,
    V13LeagueConfig,
    build_seat_layout,
    compute_multistep_rnad_targets,
    compute_v13_aux_value_losses,
    load_frozen_pass_ihbn,
    rebalance_cohort_fractions,
    trick_stratified_normalize_adv,
)


# ---------------------------------------------------------------------------
# 1. Configuration & Distributed (DDP) Helpers
# ---------------------------------------------------------------------------


@dataclass
class V12Config:
    # Architecture & precision
    arch: str = "v4a"                     # "v4a", "v4b", "v4c", "v4a_small", "v4a_large", "v4a_xl", "v4a_512"
    arch_kwargs: dict[str, Any] = field(default_factory=dict)
    bf16: bool = True
    fp8_linear: bool = False              # opt-in torchao dynamic FP8 on Transformer nn.Linear (dims % 16 == 0, >= 256)
    fp8_recipe: str = "rowwise"           # "rowwise" | "tensorwise"
    compile_train: bool = True
    compile_env: bool = True
    async_rollout: bool = False           # opt-in double-buffered CUDA stream overlap (rollout_stream + frozen snapshot)
    grad_clip: float = 1.0

    # Training schedule
    total_steps: int = 2000               # total optimizer update steps
    batch_games: int = 2048               # concurrent 52-card hands per online rollout (per GPU rank)
    minibatch_size: int = 4096            # transitions per optimizer step (per GPU rank)
    steps_per_rollout: int = 24           # optimizer steps drawn from each fresh rollout batch (1.0 epoch @ 2048/4096)
    lr: float = 4e-4
    lr_min: float = 3e-5
    lr_oracle: float = 1e-3
    warmup_steps: int = 50
    auto_scale_lr: bool = False           # opt-in sqrt(global_MB/4096) LR scaling (clamped 2.5x) + warmup scaling
    weight_decay: float = 3e-2

    # Environment & Opponent Zoo cohort fractions (must sum to <= 1.0; remainder -> heur/champ)
    rules_id: int = 3                     # PlayOK75 WTA (qs_breaks_hearts=True, optional -26 moon)
    target_score: int = 75
    frac_self: float = 0.25               # current learning policy on all 4 seats
    frac_league: float = 0.15             # 1 learner vs 3 frozen historical league checkpoints
    frac_human: float = 0.45              # 1 learner vs 3 diverse Human-Meta opponents (hp_v3 + EmpiricalHumanPassModel)
    frac_heur: float = 0.15               # 1 learner vs 3 v10-champ / ShootMoon-heuristic opponents
    explore_temp: float = 1.05            # learner sampling temperature during rollouts
    human_temp_min: float = 0.65          # diverse Human-Meta play temperature range
    human_temp_max: float = 1.35
    league_pool_size: int = 6             # max frozen historical snapshots kept in league pool
    league_snapshot_every: int = 100      # push new frozen learner snapshot every N optimizer steps

    # v13 GPU Human-Clone Zoo + Multi-Step R-NaD / TD(λ) Value Targets (0/False preserves exact v12 behavior)
    v13_mode: bool = False                # P0-1/P0-5: util_res_flags=1 (detached base_u + 2*tanh), abs_gap/bust_danger, V4C grid_feat_dim=20
    mixed_targets: bool = False           # sample per-game target_score in {75: 0.60, 100: 0.34, 150: 0.06}
    pass_mask_frac: float = 0.0           # fraction of synthetic hands with pass visibility masked (out_known=in_known=False)
    cohort_oracle: bool = False           # append 8 cohort/learner-seat dims to OracleCriticGPU (528 -> 536)
    human_zoo_frac: float = 0.0           # >0 activates v13 GPUHumanCloneZoo & rebalances cohorts cleanly
    human_zoo_mixed_frac: float = 0.30    # fraction of human-zoo games using 2v2 opposite/adjacent learner+human seats
    human_play_paths: str = ""            # comma-separated frozen HumanPlayNet .ihbn paths (defaults to human_play_path)
    human_pass_paths: str = ""            # comma-separated optional neural HumanPassNet .ihbn paths
    human_neural_pass_frac: float = 0.25  # fraction of human-zoo passes from neural pass net when provided
    human_aggression_frac: float = 0.25   # fraction of human-zoo seats with style aggression perturbation
    human_aggression_scale: float = 0.45  # style logit bias amplitude (nats)
    human_heur_frac: float = 0.12         # fraction of human-zoo seats using human_meta heuristic
    pfsp_beta: float = 0.0                # >0 enables PFSP weighted league sampling (e.g. 1.5)
    multistep_rnad_eta: float = 0.0       # >0 enables trajectory-level multi-step R-NaD reward transform (e.g. 0.05)
    rnad_log_ratio_clip: float = 4.0      # clamp |log(pi_old / pi_mag)| in multi-step R-NaD
    value_target_mode: str = "mc"         # "mc" | "td_lambda" | "td_lambda_mc"
    value_mc_blend: float = 0.50          # MC blend weight when value_target_mode == "td_lambda_mc"
    trick_stratified_adv: bool = False    # normalize advantages per trick phase (0..3, 4..7, 8..11)
    w_aux_hand_pts: float = 0.0           # >0 enables AuxHandValueHeads exact raw & moon-adjusted hand points Huber loss
    w_aux_moon_brier: float = 0.0         # >0 enables calibrated 5-class moon probability Brier + focal CE loss
    aux_hidden_dim: int = 128             # hidden width of training-only AuxHandValueHeads

    # Loss weights & regularization
    dropout: float = 0.08                 # Transformer dropout to prevent belief overconfidence on unseen humans
    belief_logit_l2: float = 1e-4         # L2 penalty on ambiguous-card belief logits (prevents ±15 logit NLL blowup)
    w_belief_sinkhorn: float = 1.0        # capacity-calibrated Implicit-Diff Sinkhorn belief loss
    w_belief_exact_dp: float = 0.35       # exact capacity-constrained DP Gibbs NLL
    exact_dp_every: int = 64              # run exact DP loss every N steps (0 = off during train)
    exact_dp_rows: int = 32               # rows sampled per exact-DP belief step
    w_qs_aux: float = 0.50                # explicit Q♠-owner CE + Brier auxiliary loss
    w_moon_aux: float = 0.25              # explicit 5-class Moon-threat auxiliary loss
    moon_threat_weight: float = 2.0       # forensic 2.0x sample upweight on opp moon-threat states (1 opp holds all >=4 pts)
    w_ppo: float = 0.50                   # on-policy clipped PPO/GAE surrogate weight
    w_rnad_kl: float = 0.10               # Iterative MMD / R-NaD KL(pi || pi_mag) regularization weight
    ema_magnet_decay: float = 0.995       # continuous EMA magnet decay (pi_mag <- decay*pi_mag + (1-decay)*pi; 0=rollout anchor)
    w_distill_start: float = 0.50         # optional v10 teacher policy KL distillation (start)
    w_distill_end: float = 0.05           # cosine-annealed v10 distillation end weight
    w_anchor_policy_kl: float = 0.0       # v14 search-calibrated: frozen warm-start policy KL(p_ws || p_theta) anchor
    anchor_policy_temp: float = 1.0       # temperature for warm-start policy-logit KL anchor
    search_calibrated: bool = False       # v14 preset flag (warm-start v12 policy KL anchor + free belief/utility)
    w_value_nll: float = 0.25             # 149-dim factored outcome distribution NLL
    w_utility_mse: float = 10.0           # zero-leakage direct WTA match-utility MSE
    w_entropy: float = 0.015              # policy entropy bonus
    ppo_clip: float = 0.20
    gae_lambda: float = 0.95
    use_oracle_critic: bool = True        # training-only 528-dim PerfectDou Oracle Critic for GAE
    oracle_warmup_steps: int = 20         # let oracle critic warm up before PPO policy gradient activates
    cd_symmetry_aug: bool = True          # zero-cost post-trick-0 C<->D suit-symmetry augmentation

    # Real PlayOK human replay buffer (STRICTLY --split train ONLY!)
    playok_jsonl: str = ""                # e.g. /vol/data/live_hands_all.jsonl (source of locked 114-hand val split)
    human_train_jsonl: str = ""           # optional explicit pre-split train JSONL (e.g. /vol/data/human_hands_train.jsonl)
    locked_val_uids_json: str = ""        # optional locked val UIDs manifest (e.g. /vol/data/locked_playok_val_uids.json)
    playok_split_seed: int = 42           # MUST match playok_wild_eval.py (--split-seed 42)
    playok_val_frac: float = 0.20         # MUST match playok_wild_eval.py (--split-val-frac 0.20 -> 114 val hands)
    real_playok_frac: float = 0.01        # fraction of each minibatch from real PlayOK train hands (prevents memorization!)
    real_qs_oversample: float = 2.0       # oversample ambiguous-Q♠ real PlayOK belief states
    real_human_play_bc: float = 0.0       # optional BC aux on real human plays (default 0: train GM policy, not human plays!)

    # Paths & assets
    models_dir: str = str(REPO_ROOT / "models")
    core_dir: str = str(REPO_ROOT / "src" / "core")
    self_play_pass_ckpt: str = ""         # optional stronger pass IHBN for self-play tables (e.g. /vol/v12/pass_v12_compat.ihbn)
    human_play_path: str = ""             # e.g. /vol/data/human_meta_play_v2.ihbn
    human_bundle_path: str = ""           # e.g. /vol/data/human_play_v4_bundle.pt (contains updated EmpiricalHumanPassModel)
    out_dir: str = "ml/checkpoints/v12_online"
    resume: str = "auto"                  # "auto" | "never" | "<path/to/ckpt.pt>"
    warm_start_ckpt: str = ""             # optional warm-start weights (resets step/opt; auto-pads V4C grid_in_proj 19->20 & resets util_res on 0->1)

    # Evaluation, profiling & checkpointing
    eval_every: int = 100
    self_val_games: int = 256             # held-out CRN validation games across 5 plies
    ckpt_every: int = 100
    log_every: int = 20
    profile_steady: bool = True           # collect sub-stage CUDA event breakdown on rollout #2 & steps 10..25
    max_wall_minutes: float = 0.0         # 0 = unlimited
    seed: int = 42


def setup_distributed() -> tuple[int, int, int, torch.device]:
    """Initialize DDP automatically when launched via `torchrun`, else single-GPU/CPU."""
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if not dist.is_initialized():
            dist.init_process_group(backend=backend, init_method="env://")
        if torch.cuda.is_available():
            torch.cuda.set_device(local_rank)
            device = torch.device(f"cuda:{local_rank}")
        else:
            device = torch.device("cpu")
        return rank, world_size, local_rank, device

    if torch.cuda.is_available():
        return 0, 1, 0, torch.device("cuda:0")
    return 0, 1, 0, torch.device("cpu")


def cleanup_distributed() -> None:
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def _unwrap_model(m: nn.Module) -> nn.Module:
    while hasattr(m, "module") or hasattr(m, "_orig_mod"):
        if hasattr(m, "module"):
            m = m.module
        elif hasattr(m, "_orig_mod"):
            m = m._orig_mod
    return m


def _atomic_torch_save(obj: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    torch.save(obj, tmp)
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _to_cpu_detached(obj: Any) -> Any:
    """Recursively detach and clone tensors onto CPU so async writers never race with `opt.step()`."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().to("cpu", non_blocking=False).clone()
    if isinstance(obj, dict):
        return {k: _to_cpu_detached(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_cpu_detached(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_cpu_detached(v) for v in obj)
    return obj


class _AsyncCheckpointSaver:
    """Single-worker background checkpoint writer preventing multi-GPU fsync stalls on rank 0."""

    def __init__(self, *, enabled: bool = True):
        self.enabled = bool(enabled)
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None

    def flush(self) -> None:
        if self._thread is not None:
            self._thread.join()
            self._thread = None
        if self._error is not None:
            err = self._error
            self._error = None
            raise err

    def save(
        self,
        payload: dict[str, Any],
        path: Path,
        *,
        post_hook: Callable[[], None] | None = None,
    ) -> None:
        self.flush()
        if not self.enabled:
            _atomic_torch_save(payload, path)
            if post_hook is not None:
                post_hook()
            return
        cpu_payload = _to_cpu_detached(payload)

        def _worker() -> None:
            try:
                _atomic_torch_save(cpu_payload, path)
                if post_hook is not None:
                    post_hook()
            except BaseException as exc:  # pragma: no cover
                self._error = exc

        self._thread = threading.Thread(target=_worker, daemon=True)
        self._thread.start()


def compute_scaled_lr_schedule(
    lr: float,
    lr_min: float,
    warmup_steps: int,
    minibatch_size: int,
    world_size: int,
    *,
    auto_scale: bool,
    ref_global_mb: int = 4096,
    max_lr_mult: float = 2.5,
) -> tuple[float, float, int, float]:
    """Scale LR by `min(2.5, sqrt(global_MB / 4096))` and extend warmup for large multi-GPU batches."""
    global_mb = max(1, int(minibatch_size) * max(1, int(world_size)))
    if not auto_scale or global_mb <= ref_global_mb:
        return float(lr), float(lr_min), int(warmup_steps), 1.0
    batch_ratio = float(global_mb) / float(ref_global_mb)
    mult = min(float(max_lr_mult), math.sqrt(batch_ratio))
    eff_lr = float(lr) * mult
    eff_lr_min = float(lr_min) * mult
    eff_warmup = max(
        int(warmup_steps),
        min(300, int(round(50.0 * (1.0 + math.log2(max(1.0, batch_ratio)))))),
    )
    return eff_lr, eff_lr_min, eff_warmup, mult


_FP8_BLOCK_PREFIXES = ("hist_blocks.", "card_blocks.", "axial_blocks.", "stem_blocks.", "blocks.")
_FP8_EXCLUDE_SUBSTRINGS = (
    "head",
    "emb",
    "global",
    "pool",
    "utility",
    "belief",
    "policy",
    "value",
    "pass",
    "sinkhorn",
    "film",
)


def _fp8_linear_filter(mod: nn.Module, fqn: str) -> bool:
    """Select only Transformer block `nn.Linear` projections with dims >= 256 and divisible by 16."""
    if not isinstance(mod, nn.Linear):
        return False
    if mod.in_features < 256 or mod.out_features < 256:
        return False
    if (mod.in_features % 16 != 0) or (mod.out_features % 16 != 0):
        return False
    if not fqn.startswith(_FP8_BLOCK_PREFIXES):
        return False
    fqn_l = fqn.lower()
    if any(ex in fqn_l for ex in _FP8_EXCLUDE_SUBSTRINGS):
        return False
    return True


def apply_fp8_linear_training(
    model: nn.Module,
    *,
    recipe: str = "rowwise",
    device: torch.device,
    is_main: bool = True,
) -> tuple[bool, dict[str, Any]]:
    """Apply `torchao` dynamic FP8 to eligible Transformer `nn.Linear` layers with graceful fallback.

    Embeddings, global encoders, pooling projections, Sinkhorn belief head, and policy/value/utility
    heads remain in BF16/FP32 for exact numerical stability.
    """
    eligible = [fqn for fqn, mod in model.named_modules() if _fp8_linear_filter(mod, fqn)]
    if not eligible:
        if is_main:
            print("[v12] --fp8-linear skipped: no eligible Transformer nn.Linear layers (dims % 16 == 0 and >= 256)", flush=True)
        return False, {"active": False, "reason": "no_eligible_layers", "eligible_layers": 0}

    if device.type != "cuda":
        if is_main:
            print(f"[v12] --fp8-linear fallback to BF16/FP32 on non-CUDA device={device} ({len(eligible)} eligible layers)", flush=True)
        return False, {"active": False, "reason": "non_cuda", "eligible_layers": len(eligible)}

    cap = torch.cuda.get_device_capability(device)
    if cap < (8, 9):
        if is_main:
            print(f"[v12] --fp8-linear fallback to BF16: GPU sm_{cap[0]}{cap[1]} lacks native FP8 Tensor Cores (need >= sm_89)", flush=True)
        return False, {"active": False, "reason": f"unsupported_sm_{cap[0]}{cap[1]}", "eligible_layers": len(eligible)}

    try:
        from torchao.float8 import Float8LinearConfig, convert_to_float8_training  # type: ignore[import-not-found]
    except Exception as exc:
        if is_main:
            print(f"[v12] --fp8-linear fallback to BF16: torchao.float8 unavailable ({exc})", flush=True)
        return False, {"active": False, "reason": "torchao_unavailable", "eligible_layers": len(eligible)}

    try:
        if hasattr(Float8LinearConfig, "from_recipe_name"):
            fp8_cfg = Float8LinearConfig.from_recipe_name(recipe)
        else:
            fp8_cfg = Float8LinearConfig()
        convert_to_float8_training(model, config=fp8_cfg, module_filter_fn=_fp8_linear_filter)
    except Exception as exc:
        if is_main:
            print(f"[v12] --fp8-linear fallback to BF16: convert_to_float8_training failed ({exc})", flush=True)
        return False, {"active": False, "reason": f"convert_failed:{exc}", "eligible_layers": len(eligible)}

    if is_main:
        print(
            f"[v12] FP8 dynamic training ACTIVE (recipe={recipe}, sm_{cap[0]}{cap[1]}): "
            f"converted {len(eligible)} Transformer nn.Linear layers (embeddings/Sinkhorn/heads kept in BF16/FP32)",
            flush=True,
        )
    return True, {
        "active": True,
        "recipe": recipe,
        "sm": f"sm_{cap[0]}{cap[1]}",
        "converted_layers": len(eligible),
    }


def configure_sdpa_for_device(
    device: torch.device,
    *,
    arch: str = "v4c",
    minibatch_size: int = 4096,
    batch_games: int = 2048,
    is_main: bool = True,
) -> dict[str, Any]:
    """Configure SDPA backends safely across Hopper (`sm_90`) and Blackwell (`sm_100`).

    Root cause discovered on NVIDIA B200 (`sm_100`, PyTorch 2.11+cu128):
      - `V4C` axial suit-attention reshapes `[B, 4, 13, D] -> [B*13, H, 4, Dh]`.
      - CUDA hardware limits `gridDim.y` and `gridDim.z` to 16-bit (`65,535`).
      - Whenever `max(minibatch_size, batch_games) * 13 > 65,535` (i.e. `B >= 5042`, e.g. `8192 * 13 = 106,496`),
        `cudnn_sdp`, `flash_sdp` (`_scaled_dot_product_flash_attention`), AND `mem_efficient_sdp` ALL crash with
        `cudaErrorInvalidConfiguration`! Disabling all three routes cleanly to Inductor-compiled `math_sdp`
        (cuBLAS strided batched BF16 GEMM + fused softmax, no 16-bit grid limit).
      - When `max(B) * 13 <= 65,535` (e.g. `MB=4096, batch_games=4096 -> 53,248`), `flash_sdp` +
        `mem_efficient_sdp` run cleanly at full Tensor Core speed on Blackwell (`sm_100`), with only
        `cudnn_sdp` disabled to avoid cuDNN 9.19 short-sequence graph issues.
    """
    configure_h100_sdpa_for_short_seq()
    if device.type != "cuda":
        return {"cudnn_sdp": False, "mem_efficient_sdp": False, "flash_sdp": False, "math_sdp": True}

    cap = torch.cuda.get_device_capability(device)
    max_b = max(int(minibatch_size), int(batch_games))
    force_math = os.environ.get("IRONHEART_FORCE_MATH_SDP", "0") == "1"

    if force_math:
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
        if hasattr(torch.backends.cuda, "enable_flash_sdp"):
            torch.backends.cuda.enable_flash_sdp(False)
        if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
            torch.backends.cuda.enable_mem_efficient_sdp(False)
        if hasattr(torch.backends.cuda, "enable_math_sdp"):
            torch.backends.cuda.enable_math_sdp(True)
        if is_main:
            print(
                f"[v12] SDPA guard (sm_{cap[0]}{cap[1]}, IRONHEART_FORCE_MATH_SDP=1): "
                f"disabled cudnn/flash/mem_efficient_sdp -> Inductor math_sdp",
                flush=True,
            )
    elif cap >= (10, 0):
        # On Blackwell sm_100 (torch 2.11+cu128), FlashAttention-2 backward triggers Xid 31
        # on short/high-batch tensors and is slower than CUTLASS mem_efficient_sdp at S<=64;
        # axial S=4/16 attention now runs direct BF16 matmul so F.sdpa only sees B<=max_b.
        use_flash = os.environ.get("IRONHEART_ENABLE_FLASH_SDP", "0") == "1"
        use_mem = os.environ.get("IRONHEART_DISABLE_MEM_EFFICIENT_SDP", "0") != "1"
        if hasattr(torch.backends.cuda, "enable_cudnn_sdp"):
            torch.backends.cuda.enable_cudnn_sdp(False)
        if hasattr(torch.backends.cuda, "enable_mem_efficient_sdp"):
            torch.backends.cuda.enable_mem_efficient_sdp(use_mem)
        if hasattr(torch.backends.cuda, "enable_flash_sdp"):
            torch.backends.cuda.enable_flash_sdp(use_flash)
        if hasattr(torch.backends.cuda, "enable_math_sdp"):
            torch.backends.cuda.enable_math_sdp(True)
        if is_main:
            print(
                f"[v12] SDPA guard (sm_{cap[0]}{cap[1]}, max_B={max_b}): "
                f"cudnn_sdp=False flash_sdp={use_flash} mem_efficient_sdp={use_mem} math_sdp=True",
                flush=True,
            )

    return {
        "sm": f"sm_{cap[0]}{cap[1]}",
        "cudnn_sdp": bool(torch.backends.cuda.cudnn_sdp_enabled()) if hasattr(torch.backends.cuda, "cudnn_sdp_enabled") else False,
        "mem_efficient_sdp": bool(torch.backends.cuda.mem_efficient_sdp_enabled()) if hasattr(torch.backends.cuda, "mem_efficient_sdp_enabled") else True,
        "flash_sdp": bool(torch.backends.cuda.flash_sdp_enabled()) if hasattr(torch.backends.cuda, "flash_sdp_enabled") else False,
        "math_sdp": bool(torch.backends.cuda.math_sdp_enabled()) if hasattr(torch.backends.cuda, "math_sdp_enabled") else True,
    }


def _detach_plain_tensor(t: torch.Tensor) -> torch.Tensor:
    """Return a plain detached `torch.Tensor` (safely dequantizing any torchao tensor subclass)."""
    d = t.detach()
    if type(d) is not torch.Tensor:
        if hasattr(d, "dequantize"):
            d = d.dequantize()
        else:
            d = d.to(dtype=torch.float32)
    return d


def _plain_state_dict(model: nn.Module) -> dict[str, torch.Tensor]:
    """Extract a clean BF16/FP32-compatible `state_dict` free of FP8 wrapper metadata."""
    raw = _unwrap_model(model)
    return {k: _detach_plain_tensor(v) for k, v in raw.state_dict().items()}


def _match_params_by_name(
    dst_model: nn.Module,
    src_model: nn.Module,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """Match parameters between a clean BF16 shadow/EMA model and a live (possibly FP8) model by name."""
    src_map = dict(_unwrap_model(src_model).named_parameters())
    dst_list: list[torch.Tensor] = []
    src_list: list[torch.Tensor] = []
    for name, p_dst in _unwrap_model(dst_model).named_parameters():
        p_src = src_map.get(name)
        if p_src is not None and p_src.shape == p_dst.shape:
            dst_list.append(p_dst)
            src_list.append(_detach_plain_tensor(p_src))
    return dst_list, src_list


@torch.no_grad()
def _foreach_copy_safe(dst_list: list[torch.Tensor], src_list: list[torch.Tensor]) -> None:
    if not dst_list:
        return
    try:
        torch._foreach_copy_(dst_list, src_list)
    except Exception:
        for d, s in zip(dst_list, src_list):
            d.copy_(_detach_plain_tensor(s))


@torch.no_grad()
def _foreach_lerp_safe(dst_list: list[torch.Tensor], src_list: list[torch.Tensor], weight: float) -> None:
    if not dst_list:
        return
    try:
        torch._foreach_lerp_(dst_list, src_list, weight)
    except Exception:
        for d, s in zip(dst_list, src_list):
            d.lerp_(_detach_plain_tensor(s).to(dtype=d.dtype), weight)


# ---------------------------------------------------------------------------
# 2. Pluggable Architecture Factory (`v4a` + `ml/arch_v4_variants.py` plugins)
# ---------------------------------------------------------------------------


V4A_PRESETS: dict[str, dict[str, Any]] = {
    "v4a": dict(d_model=256, n_heads=4, d_ff=768, n_hist_layers=2, n_card_layers=4, utility_hidden=128),
    "v4a_base": dict(d_model=256, n_heads=4, d_ff=768, n_hist_layers=2, n_card_layers=4, utility_hidden=128),
    "v4a_small": dict(d_model=192, n_heads=3, d_ff=512, n_hist_layers=2, n_card_layers=3, utility_hidden=128),
    "v4a_large": dict(d_model=320, n_heads=5, d_ff=896, n_hist_layers=3, n_card_layers=6, utility_hidden=192),
    "v4a_xl": dict(d_model=384, n_heads=6, d_ff=1024, n_hist_layers=3, n_card_layers=6, utility_hidden=192),
    "v4a_512": dict(d_model=512, n_heads=8, d_ff=1536, n_hist_layers=4, n_card_layers=6, utility_hidden=256),
}


def normalize_v4_output(out: Any) -> V4ModelOutput:
    """Normalize dict or dataclass outputs from any challenger model into `V4ModelOutput`."""
    if isinstance(out, V4ModelOutput):
        return out
    if isinstance(out, dict):
        return V4ModelOutput(
            policy_logits=out["policy_logits"],
            masked_policy_logits=out.get("masked_policy_logits", out["policy_logits"]),
            value_logits=out.get("value_logits"),
            utility_residual=out.get("utility_residual"),
            utility_pred=out.get("utility_pred"),
            belief_logits=out.get("belief_logits"),
            masked_belief_logits=out.get("masked_belief_logits", out.get("belief_logits")),
        )
    return V4ModelOutput(
        policy_logits=out.policy_logits,
        masked_policy_logits=getattr(out, "masked_policy_logits", out.policy_logits),
        value_logits=getattr(out, "value_logits", None),
        utility_residual=getattr(out, "utility_residual", None),
        utility_pred=getattr(out, "utility_pred", None),
        belief_logits=getattr(out, "belief_logits", None),
        masked_belief_logits=getattr(out, "masked_belief_logits", getattr(out, "belief_logits", None)),
    )


def build_v12_model(arch: str = "v4a", **overrides: Any) -> tuple[nn.Module, dict[str, Any]]:
    """Pluggable architecture factory for `v4a` and any challenger in `ml/arch_v4_variants.py`.

    Returns `(model, meta_dict)` where `meta_dict` includes `arch`, `params`, and `train_mflops`.
    """
    key = arch.strip()
    key_l = key.lower()
    if key_l in V4A_PRESETS:
        cfg_kw = dict(V4A_PRESETS[key_l])
        cfg_kw.update(overrides)
        t_cfg = V4TeacherConfig(**cfg_kw)
        model = PlayBeliefTransformerV4(t_cfg)
        flops = estimate_teacher_flops(t_cfg, hist_len=52)
        return model, {
            "arch": key_l,
            "class": type(model).__name__,
            "config": asdict(t_cfg),
            "params": count_parameters(model),
            "train_mflops": float(flops["train_mflops"]),
            "fwd_mflops": float(flops["fwd_mflops"]),
        }

    # Dynamic plugin discovery from `ml/arch_v4_variants.py`!
    try:
        vmod = importlib.import_module("arch_v4_variants")
    except ModuleNotFoundError as exc:
        raise ValueError(
            f"Unknown arch={arch!r}. Built-ins: {sorted(V4A_PRESETS)}. "
            f"`ml/arch_v4_variants.py` not found."
        ) from exc

    model: nn.Module | None = None
    for fn_name in ("build_v4_model", "build_variant", "build_model", "make_model", "create_model"):
        fn = getattr(vmod, fn_name, None)
        if callable(fn):
            try:
                model = fn(key, **overrides)
                break
            except (KeyError, ValueError):
                pass
    if model is None:
        for reg_name in ("ARCH_REGISTRY", "VARIANTS", "MODEL_REGISTRY", "REGISTRY"):
            reg = getattr(vmod, reg_name, None)
            if isinstance(reg, dict) and (key in reg or key.upper() in reg or key_l in reg):
                entry = reg.get(key, reg.get(key.upper(), reg.get(key_l)))
                model = entry(**overrides) if callable(entry) else entry
                break
    if model is None and hasattr(vmod, key):
        cls_or_fn = getattr(vmod, key)
        if callable(cls_or_fn):
            model = cls_or_fn(**overrides)

    if model is None:
        raise ValueError(
            f"Architecture {arch!r} not found in built-ins {sorted(V4A_PRESETS)} "
            f"or in `ml/arch_v4_variants.py`."
        )

    # Estimate FLOPs at executed tensor length (hist_len=52) via variant estimator if exposed.
    params = count_parameters(model)
    base_flops = estimate_teacher_flops(V4TeacherConfig(), hist_len=52)
    est_fn = getattr(vmod, "estimate_variant_flops", None)
    if callable(est_fn):
        try:
            fl = est_fn(model, hist_len=52)
        except TypeError:
            fl = est_fn(key, hist_len=52)
        train_mflops = float(fl["train_mflops"])
        fwd_mflops = float(fl["fwd_mflops"])
    else:
        scale = params / max(1.0, float(count_parameters(PlayBeliefTransformerV4(V4TeacherConfig()))))
        train_mflops = float(base_flops["train_mflops"]) * scale
        fwd_mflops = float(base_flops["fwd_mflops"]) * scale

    cfg_obj = getattr(model, "cfg", None)
    cfg_dict = asdict(cfg_obj) if dataclasses.is_dataclass(cfg_obj) else dict(overrides)
    return model, {
        "arch": key_l,
        "class": type(model).__name__,
        "config": cfg_dict,
        "params": params,
        "train_mflops": train_mflops,
        "fwd_mflops": fwd_mflops,
    }


# ---------------------------------------------------------------------------
# 3. Fast Incremental V4 Feature Extraction + Exact Post-Trick-0 C<->D Symmetry
# ---------------------------------------------------------------------------


class _V4SymTables:
    """Cached per-device C<->D suit-symmetry tables for `V4TeacherInputs`."""

    _cache: dict[torch.device, "_V4SymTables"] = {}

    def __init__(self, device: torch.device):
        self.device = device
        cd_card = list(range(13, 26)) + list(range(0, 13)) + list(range(26, 52))
        self.cd_card_52 = torch.tensor(cd_card, device=device, dtype=torch.long)
        self.cd_card_53 = torch.tensor(cd_card + [52], device=device, dtype=torch.long)
        # Global features [66]: voids_rel at 13..28 (4 seats x 4 suits), my_suit_cnt at 41..44
        gf = list(range(66))
        for r in range(4):
            c0 = 13 + r * 4
            gf[c0], gf[c0 + 1] = gf[c0 + 1], gf[c0]
        gf[41], gf[42] = gf[42], gf[41]
        self.cd_global_66 = torch.tensor(gf, device=device, dtype=torch.long)

        # History slot constants for length 52
        slots = torch.arange(52, device=device, dtype=torch.long)
        self.slots_52 = slots
        self.slot_trick_52 = slots // 4
        self.slot_pos_52 = slots % 4
        self.ply_vals = torch.arange(52, device=device, dtype=torch.long)
        self.ti_vals = self.ply_vals // 4
        self.tl_vals = self.ply_vals % 4
        self.arange4 = torch.arange(4, device=device, dtype=torch.long)
        self.arange52 = torch.arange(52, device=device, dtype=torch.long)
        self.rules_oh_4 = torch.eye(4, device=device, dtype=torch.float32)

    @classmethod
    def get(cls, device: torch.device) -> "_V4SymTables":
        dev = torch.device(device)
        t = cls._cache.get(dev)
        if t is None:
            t = cls(dev)
            cls._cache[dev] = t
        return t


class _PolicyOnlyWrapper(nn.Module):
    """Thin zero-copy wrapper returning `policy_logits` only for static-shape `torch.compile`."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = net

    def forward(self, inp: V4TeacherInputs) -> torch.Tensor:
        return normalize_v4_output(self.net(inp, policy_only=True)).policy_logits


def _sinkhorn_solve_nograd_core(
    logits_52_3: torch.Tensor,
    allowed_free: torch.Tensor,
    caps: torch.Tensor,
) -> torch.Tensor:
    """Static-shape 8-iter Sinkhorn + 5-iter Newton dual solver (no_grad -> compiles cleanly in ~2s!)."""
    with torch.no_grad():
        _, lam = sinkhorn_marginals(logits_52_3.detach(), allowed_free, caps, num_iters=8, newton_steps=5)
    return lam


def _sinkhorn_ift_loss_core(
    logits_156: torch.Tensor,
    owner: torch.Tensor,
    dom_mask: torch.Tensor,
    lam_star: torch.Tensor,
    qs_weight: float = 3.0,
    brier_weight: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact 1-step Straight-Through Implicit Function Theorem Sinkhorn loss (zero loops, compile-fast!).

    Forward value is bit-for-bit identical to `gpu_belief_dp.sinkhorn_belief_loss_gpu` (`0.0` diff);
    backward gradient matches unrolled Sinkhorn+Newton to `< 1e-5` via `-H^{-1} d(colsum)/d(logits)`.
    """
    logits = logits_156.float().view(-1, 52, 3)
    dev = logits.device
    allowed = _allowed_from_dom(dom_mask)
    free, caps = _free_and_caps(owner, allowed, None, None)
    allowed_free = allowed & free[:, :, None]
    allowed_eff = allowed_free & (caps[:, None, :] > 0)
    free_rows = allowed_eff.any(dim=2)
    active = free_rows.any(dim=1)
    c = caps.float()
    row_weights = free_rows[:, :, None].float()
    live = (c > 0).float()
    live_count = live.sum(1, keepdim=True).clamp_min(1.0)
    identity = torch.eye(3, device=dev).unsqueeze(0)
    zero = torch.zeros((), device=dev)
    forbidden = torch.full((), _NEG, device=dev)

    # Single differentiable implicit-function Newton step at converged lam_star
    adj0 = torch.where(allowed_eff, logits + lam_star[:, None, :], forbidden)
    p0 = torch.softmax(adj0, dim=2) * row_weights
    col0 = p0.sum(dim=1)
    g0 = col0 - c
    p0_d = p0.detach()
    col0_d = col0.detach()
    gmax_d = g0.detach().abs().amax(dim=1).clamp_min(1.0)
    hess = torch.diag_embed(col0_d) - torch.einsum("btj,btk->bjk", p0_d, p0_d)
    hess = hess + identity * (1e-6 + 1e-2 * gmax_d[:, None, None])
    dlam = _solve_3x3(hess, -g0)
    dlam = (dlam - (dlam * live).sum(1, keepdim=True) / live_count) * live
    dlam = torch.where(active[:, None], dlam, zero)
    lam = lam_star + (dlam - dlam.detach())

    adj = torch.where(allowed_eff, logits + lam[:, None, :], forbidden)
    log_p = adj - torch.logsumexp(adj, dim=2, keepdim=True)
    p = torch.where(allowed_eff, torch.exp(log_p) * row_weights, zero)

    own_safe = owner.long().clamp(0, 2)
    p_true = p.gather(2, own_safe[:, :, None]).squeeze(2)
    nll_cell = -torch.log(p_true.clamp_min(1e-12))
    w = free.float()
    qs_mask_52 = (torch.arange(52, device=dev) == QS_INDEX).float().unsqueeze(0)
    w_tot = w * (1.0 + (float(qs_weight) - 1.0) * qs_mask_52)
    loss_nll = (nll_cell * w_tot).sum() / w_tot.sum().clamp_min(1.0)

    qs_mask = free[:, QS_INDEX].float()
    p_qs = p[:, QS_INDEX, :]
    y_qs = F.one_hot(own_safe[:, QS_INDEX], 3).float()
    qs_brier_row = (p_qs - y_qs).square().sum(dim=1)
    loss_brier = (qs_brier_row * qs_mask).sum() / qs_mask.sum().clamp_min(1.0)
    loss = loss_nll + float(brier_weight) * loss_brier
    return loss, p, free


class _FastImplicitSinkhornLoss:
    """Two-stage compiled Implicit-Diff Sinkhorn belief loss (no_grad solver + 1-step IFT autograd)."""

    def __init__(self, device: torch.device, *, compile_fn: bool = True, qs_weight: float = 3.0, brier_weight: float = 1.0):
        self.qs_weight = float(qs_weight)
        self.brier_weight = float(brier_weight)
        self._solve_fn = _sinkhorn_solve_nograd_core
        self._ift_fn = _sinkhorn_ift_loss_core
        if compile_fn and device.type == "cuda":
            try:
                self._solve_fn = torch.compile(_sinkhorn_solve_nograd_core, dynamic=False)
                self._ift_fn = torch.compile(_sinkhorn_ift_loss_core, dynamic=False)
            except Exception as exc:
                print(f"[v12] fast implicit Sinkhorn compile fallback to eager: {exc}", flush=True)

    def __call__(
        self,
        bel_156: torch.Tensor,
        owner: torch.Tensor,
        dom_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        with torch.no_grad():
            logits_d = bel_156.detach().float().view(-1, 52, 3)
            allowed = _allowed_from_dom(dom_mask)
            free, caps = _free_and_caps(owner, allowed, None, None)
            lam_star = self._solve_fn(logits_d, allowed & free[:, :, None], caps)
        return self._ift_fn(bel_156, owner, dom_mask, lam_star, self.qs_weight, self.brier_weight)


def _swap_cd_core(
    card_bin: torch.Tensor,
    domain_mask: torch.Tensor,
    card_played_actor: torch.Tensor,
    card_played_trick: torch.Tensor,
    card_played_pos: torch.Tensor,
    hist_card: torch.Tensor,
    global_feats: torch.Tensor,
    legal_mask: torch.Tensor,
    tactical_24: torch.Tensor,
    swap_mask: torch.Tensor,
    action: torch.Tensor,
    anchor_logp: torch.Tensor,
    v10_pol: torch.Tensor,
    owner: torch.Tensor,
    dom_mask: torch.Tensor,
    p52: torch.Tensor,
    p53: torch.Tensor,
    pg: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    m1 = swap_mask.bool()
    m2 = m1.unsqueeze(1)
    m3 = m1.unsqueeze(1).unsqueeze(2)
    return (
        torch.where(m3, card_bin[:, p52, :], card_bin),
        torch.where(m3, domain_mask[:, p52, :], domain_mask),
        torch.where(m2, card_played_actor[:, p52], card_played_actor),
        torch.where(m2, card_played_trick[:, p52], card_played_trick),
        torch.where(m2, card_played_pos[:, p52], card_played_pos),
        torch.where(m2, p53[hist_card.clamp(0, 52)], hist_card),
        torch.where(m2, global_feats[:, pg], global_feats),
        torch.where(m2, legal_mask[:, p52], legal_mask),
        torch.where(m3, tactical_24[:, p52, :], tactical_24),
        torch.where(m1, p52[action], action),
        torch.where(m2, anchor_logp[:, p52], anchor_logp),
        torch.where(m2, v10_pol[:, p52], v10_pol),
        torch.where(m2, owner[:, p52], owner),
        torch.where(m2, dom_mask[:, p52], dom_mask),
    )


def swap_cd_v4_inputs(
    inp: V4TeacherInputs,
    swap_mask: torch.Tensor,
    *,
    action: torch.Tensor | None = None,
    anchor_logp: torch.Tensor | None = None,
    v10_pol: torch.Tensor | None = None,
    owner: torch.Tensor | None = None,
    dom_mask: torch.Tensor | None = None,
    core: Callable | None = None,
) -> tuple[
    V4TeacherInputs,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
    torch.Tensor | None,
]:
    """Exact GPU Clubs<->Diamonds (C<->D) suit-isomorphism augmentation for `V4TeacherInputs`.

    Caller MUST pass `swap_mask` already zeroed on `trick_idx == 0` (2♣ opening-lead asymmetry).
    All scalar/seat targets (`adv`, `target_u01`, `octx`, `hearts_rel`, `queen_rel`) are invariant!
    """
    dev = inp.card_bin.device
    st = _V4SymTables.get(dev)
    p52 = st.cd_card_52
    p53 = st.cd_card_53
    pg = st.cd_global_66

    if (
        core is not None
        and inp.tactical_24 is not None
        and action is not None
        and anchor_logp is not None
        and v10_pol is not None
        and owner is not None
        and dom_mask is not None
    ):
        (
            cb, dm, cpa, cpt, cpp, hc, gf, lm, tac,
            out_act, out_anc, out_v10, out_own, out_dom,
        ) = core(
            inp.card_bin, inp.domain_mask, inp.card_played_actor, inp.card_played_trick,
            inp.card_played_pos, inp.hist_card, inp.global_feats, inp.legal_mask, inp.tactical_24,
            swap_mask, action, anchor_logp, v10_pol, owner, dom_mask, p52, p53, pg,
        )
        new_inp = V4TeacherInputs(
            card_bin=cb, domain_mask=dm, card_played_actor=cpa, card_played_trick=cpt,
            card_played_pos=cpp, hist_card=hc, hist_actor=inp.hist_actor, hist_trick=inp.hist_trick,
            hist_pos=inp.hist_pos, hist_flags=inp.hist_flags, hist_valid=inp.hist_valid,
            global_feats=gf, score_ctx=inp.score_ctx, legal_mask=lm, tactical_24=tac, base_u=inp.base_u,
        )
        return new_inp, out_act, out_anc, out_v10, out_own, out_dom

    m1 = swap_mask.bool()
    m2 = m1.unsqueeze(1)
    m3 = m1.unsqueeze(1).unsqueeze(2)

    new_inp = V4TeacherInputs(
        card_bin=torch.where(m3, inp.card_bin[:, p52, :], inp.card_bin),
        domain_mask=torch.where(m3, inp.domain_mask[:, p52, :], inp.domain_mask),
        card_played_actor=torch.where(m2, inp.card_played_actor[:, p52], inp.card_played_actor),
        card_played_trick=torch.where(m2, inp.card_played_trick[:, p52], inp.card_played_trick),
        card_played_pos=torch.where(m2, inp.card_played_pos[:, p52], inp.card_played_pos),
        hist_card=torch.where(m2, p53[inp.hist_card.clamp(0, 52)], inp.hist_card),
        hist_actor=inp.hist_actor,
        hist_trick=inp.hist_trick,
        hist_pos=inp.hist_pos,
        hist_flags=inp.hist_flags,
        hist_valid=inp.hist_valid,
        global_feats=torch.where(m2, inp.global_feats[:, pg], inp.global_feats),
        score_ctx=inp.score_ctx,
        legal_mask=torch.where(m2, inp.legal_mask[:, p52], inp.legal_mask),
        tactical_24=torch.where(m3, inp.tactical_24[:, p52, :], inp.tactical_24)
        if inp.tactical_24 is not None
        else None,
        base_u=inp.base_u,
    )
    out_act = torch.where(m1, p52[action], action) if action is not None else None
    out_anc = torch.where(m2, anchor_logp[:, p52], anchor_logp) if anchor_logp is not None else None
    out_v10 = torch.where(m2, v10_pol[:, p52], v10_pol) if v10_pol is not None else None
    out_own = torch.where(m2, owner[:, p52], owner) if owner is not None else None
    out_dom = torch.where(m2, dom_mask[:, p52], dom_mask) if dom_mask is not None else None
    return new_inp, out_act, out_anc, out_v10, out_own, out_dom


def slice_v4_inputs(inp: V4TeacherInputs, idx: torch.Tensor | slice) -> V4TeacherInputs:
    return V4TeacherInputs(
        card_bin=inp.card_bin[idx],
        domain_mask=inp.domain_mask[idx],
        card_played_actor=inp.card_played_actor[idx],
        card_played_trick=inp.card_played_trick[idx],
        card_played_pos=inp.card_played_pos[idx],
        hist_card=inp.hist_card[idx],
        hist_actor=inp.hist_actor[idx],
        hist_trick=inp.hist_trick[idx],
        hist_pos=inp.hist_pos[idx],
        hist_flags=inp.hist_flags[idx],
        hist_valid=inp.hist_valid[idx],
        global_feats=inp.global_feats[idx],
        score_ctx=inp.score_ctx[idx],
        legal_mask=inp.legal_mask[idx],
        tactical_24=inp.tactical_24[idx] if inp.tactical_24 is not None else None,
        base_u=inp.base_u[idx] if inp.base_u is not None else None,
    )


def concat_v4_inputs(parts: list[V4TeacherInputs]) -> V4TeacherInputs:
    return V4TeacherInputs(
        card_bin=torch.cat([p.card_bin for p in parts], dim=0),
        domain_mask=torch.cat([p.domain_mask for p in parts], dim=0),
        card_played_actor=torch.cat([p.card_played_actor for p in parts], dim=0),
        card_played_trick=torch.cat([p.card_played_trick for p in parts], dim=0),
        card_played_pos=torch.cat([p.card_played_pos for p in parts], dim=0),
        hist_card=torch.cat([p.hist_card for p in parts], dim=0),
        hist_actor=torch.cat([p.hist_actor for p in parts], dim=0),
        hist_trick=torch.cat([p.hist_trick for p in parts], dim=0),
        hist_pos=torch.cat([p.hist_pos for p in parts], dim=0),
        hist_flags=torch.cat([p.hist_flags for p in parts], dim=0),
        hist_valid=torch.cat([p.hist_valid for p in parts], dim=0),
        global_feats=torch.cat([p.global_feats for p in parts], dim=0),
        score_ctx=torch.cat([p.score_ctx for p in parts], dim=0),
        legal_mask=torch.cat([p.legal_mask for p in parts], dim=0),
        tactical_24=torch.cat([p.tactical_24 for p in parts], dim=0) if parts[0].tactical_24 is not None else None,
        base_u=torch.cat([p.base_u for p in parts], dim=0) if parts[0].base_u is not None else None,
    )


class _LiveBaseUCallback:
    """Reusable dynamo-safe callback computing detached live `base_u` from `value_logits` (P0-1).

    Instantiated once and updated via `set_context(...)` before each forward call so
    `torch.compile(train_model)` sees the exact same Python callable object (zero recompilations).
    """

    def __init__(self, util_table: GPUUtilityTable, rules_id: int = 3):
        self.util_table = util_table
        self.rules_id = int(rules_id)
        self.scores_rel: torch.Tensor | None = None
        self.h: torch.Tensor | None = None
        self.table_hearts: torch.Tensor | None = None
        self.candidate_w: torch.Tensor | None = None
        self.queen_completed: torch.Tensor | None = None
        self.queen_bundled: torch.Tensor | None = None
        self.target_score: int | torch.Tensor = 75

    def set_context(
        self,
        scores_rel: torch.Tensor,
        h: torch.Tensor,
        table_hearts: torch.Tensor,
        candidate_w: torch.Tensor,
        queen_completed: torch.Tensor,
        queen_bundled: torch.Tensor,
        target_score: int | torch.Tensor,
    ) -> None:
        self.scores_rel = scores_rel
        self.h = h
        self.table_hearts = table_hearts
        self.candidate_w = candidate_w
        self.queen_completed = queen_completed
        self.queen_bundled = queen_bundled
        self.target_score = target_score

    @torch._dynamo.disable
    def __call__(self, val_logits: torch.Tensor) -> torch.Tensor:
        assert self.scores_rel is not None and self.h is not None
        assert self.table_hearts is not None and self.candidate_w is not None
        assert self.queen_completed is not None and self.queen_bundled is not None
        return value_head_expected_u01_gpu(
            val_logits.detach(),
            self.scores_rel,
            self.h,
            self.table_hearts,
            self.candidate_w,
            self.queen_completed,
            self.queen_bundled,
            self.util_table,
            self.target_score,
            self.rules_id,
        )


def _extract_v4_step_core(
    b_idx: torch.Tensor,
    my: torch.Tensor,
    hands: torch.Tensor,
    out_cards: torch.Tensor,
    in_cards: torch.Tensor,
    voids: torch.Tensor,
    penalty_only: torch.Tensor,
    hand_sizes: torch.Tensor,
    hand_points: torch.Tensor,
    match_scores: torch.Tensor,
    played_bool: torch.Tensor,
    played_ord: torch.Tensor,
    played_actor: torch.Tensor,
    cur_trick_cards: torch.Tensor,
    current_leader: torch.Tensor,
    cur_trick_winner: torch.Tensor,
    opening_leader: torch.Tensor,
    pass_dir: torch.Tensor,
    hearts_broken: torch.Tensor,
    legal_mask: torch.Tensor,
    dom_mask_u8: torch.Tensor,
    hist_actor_abs: torch.Tensor,
    hist_f0: torch.Tensor,
    hist_f1: torch.Tensor,
    hist_f2: torch.Tensor,
    ply_t: torch.Tensor,
    ti_t: torch.Tensor,
    tl_t: torch.Tensor,
    tgt_t: torch.Tensor,
    rules_oh: torch.Tensor,
    out_known_f: torch.Tensor,
    in_known_f: torch.Tensor,
    arange4: torch.Tensor,
    arange52: torch.Tensor,
    slots_52: torch.Tensor,
    slot_trick_52: torch.Tensor,
    slot_pos_52: torch.Tensor,
    v13_mode: bool = False,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor,
]:
    """Pure-tensor static-shape core for `_IncrementalV4Tracker.extract_step` (compiles ONCE for all 48 plies!)."""
    B = b_idx.shape[0]
    abs_of_rel = (my[:, None] + arange4[None, :]) & 3

    my_hand = hands[b_idx, my]
    my_out = out_cards[b_idx, my] * (out_known_f > 0.5)
    my_in = in_cards[b_idx, my] * (in_known_f > 0.5)

    voids_rel = voids.gather(1, abs_of_rel[:, :, None].expand(B, 4, 4))
    pen_rel = penalty_only.gather(1, abs_of_rel)
    hsizes_rel = hand_sizes.gather(1, abs_of_rel)
    hpts_rel = hand_points.gather(1, abs_of_rel)
    scores_rel = match_scores.gather(1, abs_of_rel)

    d_l = dom_mask_u8.long()
    domain_mask = torch.stack([(d_l & 1) != 0, (d_l & 2) != 0, (d_l & 4) != 0], dim=2)

    valid_1d = slots_52 < ply_t
    hist_valid = valid_1d.unsqueeze(0).expand(B, 52)
    hist_actor = torch.where(hist_valid, (hist_actor_abs - my[:, None]) & 3, 4)
    hist_trick = torch.where(hist_valid, slot_trick_52.unsqueeze(0).expand(B, 52), 13)
    hist_pos = torch.where(hist_valid, slot_pos_52.unsqueeze(0).expand(B, 52), 4)
    cur_trick_m = (hist_valid & (hist_trick == ti_t)).float()
    hist_flags = torch.stack([hist_f0, hist_f1, hist_f2, cur_trick_m], dim=-1)

    ord_long = played_ord.long()
    rel_actor_card = (played_actor.long() - my[:, None]) & 3
    card_played_actor = torch.where(played_bool, rel_actor_card + 1, 0)
    card_played_trick = torch.where(played_bool, ((ord_long - 1).clamp_min(0) // 4) + 1, 0)
    card_played_pos = torch.where(played_bool, ((ord_long - 1).clamp_min(0) % 4) + 1, 0)

    # Branchless current-trick card & winner flags (zero Python loop on tl!)
    p_valid = arange4 < tl_t
    c_match = (cur_trick_cards[:, :, None].clamp(0, 51) == arange52[None, None, :]) & p_valid[None, :, None]
    in_cur_trick = c_match.any(dim=1)
    win_p = (((current_leader[:, None] + arange4[None, :]) & 3) == cur_trick_winner[:, None]) & p_valid[None, :]
    is_cur_winner = (c_match & win_p[:, :, None]).any(dim=1)

    card_bin = torch.stack(
        [
            my_hand.float(),
            my_out.float(),
            my_in.float(),
            legal_mask.float(),
            played_bool.float(),
            in_cur_trick.float(),
            is_cur_winner.float(),
        ],
        dim=-1,
    )

    s_f = scores_rel.float()
    gap = (tgt_t - s_f) / 25.0
    rel_gap = gap - gap.mean(dim=1, keepdim=True)
    rel_s = (s_f - s_f.mean(dim=1, keepdim=True)) / 25.0
    gap_slot = gap.clamp(-1.0, 4.0) if v13_mode else rel_gap
    my_suit_cnt = my_hand.view(B, 4, 13).sum(dim=2).float() / 13.0
    cur_leader_rel = (current_leader - my) & 3
    open_leader_rel = (opening_leader - my) & 3

    ti_f = (ti_t.float() / 12.0).clamp(0.0, 1.0).view(1, 1).expand(B, 1)
    tl_f = (tl_t.float() / 3.0).clamp(0.0, 1.0).view(1, 1).expand(B, 1)
    hb_f = hearts_broken.float().unsqueeze(1)

    global_feats = torch.cat(
        [
            s_f / tgt_t.clamp_min(1.0),
            rel_s,
            gap_slot,
            tgt_t / 100.0,
            voids_rel.reshape(B, 16).float(),
            pen_rel.float(),
            hsizes_rel.float() / 13.0,
            hpts_rel.float() / 26.0,
            my_suit_cnt,
            F.one_hot(pass_dir.clamp(0, 3), 4).float(),
            rules_oh.expand(B, 4),
            ti_f,
            tl_f,
            hb_f,
            out_known_f.expand(B, 1),
            in_known_f.expand(B, 1),
            F.one_hot(cur_leader_rel, 4).float(),
            F.one_hot(open_leader_rel, 4).float(),
        ],
        dim=1,
    )

    qs_live_f = (~played_bool[:, QS_INDEX]).float().unsqueeze(1)
    bu = torch.full((B, 4), 0.25, device=s_f.device, dtype=torch.float32)
    rel_s_01 = 0.5 + 0.5 * torch.tanh(rel_s)
    if v13_mode:
        bust_danger = 0.5 + 0.5 * torch.tanh((tgt_t - s_f - 26.0) / 20.0)
        score_ctx = torch.cat([bu, rel_s_01, bust_danger, ti_f, tl_f, hb_f, qs_live_f], dim=1)
    else:
        rel_gap_01 = 0.5 + 0.5 * torch.tanh(rel_gap)
        score_ctx = torch.cat([bu, rel_gap_01, rel_s_01, ti_f, tl_f, hb_f, qs_live_f], dim=1)

    return (
        card_bin, domain_mask, card_played_actor, card_played_trick, card_played_pos,
        hist_actor, hist_trick, hist_pos, hist_flags, hist_valid, global_feats, score_ctx,
    )


class _IncrementalV4Tracker:
    """O(B)-per-ply chronological history tracker with bit-for-bit parity vs `extract_v4_teacher_inputs_from_state`."""

    def __init__(
        self,
        B: int,
        device: torch.device,
        extract_core: Callable | None = None,
        *,
        v13_mode: bool = False,
    ):
        self.B = B
        self.device = device
        self.extract_core = extract_core or _extract_v4_step_core
        self.v13_mode = bool(v13_mode)
        self.hist_card = torch.full((B, 52), 52, device=device, dtype=torch.long)
        self.hist_actor_abs = torch.zeros((B, 52), device=device, dtype=torch.long)
        self.hist_f0 = torch.zeros((B, 52), device=device, dtype=torch.float32)  # followed_suit
        self.hist_f1 = torch.zeros((B, 52), device=device, dtype=torch.float32)  # took_lead
        self.hist_f2 = torch.zeros((B, 52), device=device, dtype=torch.float32)  # trick_pts_cum / 16
        self._one_f = torch.ones((1, 1), device=device, dtype=torch.float32)
        self._zero_f = torch.zeros((1, 1), device=device, dtype=torch.float32)

    def record_play(self, state: GPUHeartsState, action: torch.Tensor, ply: int) -> None:
        """Call BEFORE `step_gpu(state, action)` at ply `ply`."""
        tb = _EnvTables.get(self.device)
        actor = state.current_actor
        tl = ply % 4
        play_suit = action // 13
        play_rank = action % 13
        pts_c = tb.card_points[action]
        if tl == 0:
            followed = torch.ones((self.B,), device=self.device, dtype=torch.float32)
            took_lead = followed
            cum_pts = pts_c.float() / 16.0
        else:
            fol_b = play_suit == state.cur_lead_suit
            followed = fol_b.float()
            took_lead = (fol_b & (play_rank > state.cur_trick_win_rank)).float()
            cum_pts = (state.cur_trick_pts + pts_c).float() / 16.0
        self.hist_card[:, ply] = action
        self.hist_actor_abs[:, ply] = actor
        self.hist_f0[:, ply] = followed
        self.hist_f1[:, ply] = took_lead
        self.hist_f2[:, ply] = cum_pts

    def extract_step(
        self,
        state: GPUHeartsState,
        legal_mask: torch.Tensor,
        tactical_24: torch.Tensor | None,
        dom_mask_u8: torch.Tensor,
        *,
        out_known: bool | torch.Tensor = True,
        in_known: bool | torch.Tensor = True,
        tgt_buf: torch.Tensor | None = None,
    ) -> V4TeacherInputs:
        """Build exact `V4TeacherInputs` for current `state.current_actor` via compiled static-shape core."""
        B = self.B
        dev = self.device
        st = _V4SymTables.get(dev)
        ply = int(state.step_idx)
        if tgt_buf is not None:
            tgt_t = tgt_buf
        elif isinstance(state.target_score, torch.Tensor):
            tgt_t = state.target_score.to(device=dev, dtype=torch.float32).view(B, 1)
        else:
            tgt_t = torch.full((B, 1), float(state.target_score), device=dev, dtype=torch.float32)

        if isinstance(out_known, torch.Tensor):
            ok_f = out_known.to(device=dev, dtype=torch.float32).view(B, 1)
        else:
            ok_f = self._one_f if out_known else self._zero_f
        if isinstance(in_known, torch.Tensor):
            ik_f = in_known.to(device=dev, dtype=torch.float32).view(B, 1)
        else:
            ik_f = self._one_f if in_known else self._zero_f

        rules_oh = st.rules_oh_4[min(max(int(state.rules_id), 0), 3)].unsqueeze(0)
        (
            card_bin, domain_mask, card_played_actor, card_played_trick, card_played_pos,
            hist_actor, hist_trick, hist_pos, hist_flags, hist_valid, global_feats, score_ctx,
        ) = self.extract_core(
            state.b_idx, state.current_actor, state.hands, state.out_cards, state.in_cards,
            state.voids, state.penalty_only, state.hand_sizes, state.hand_points, state.match_scores,
            state.played_bool, state.played_ord, state.played_actor, state.cur_trick_cards,
            state.current_leader, state.cur_trick_winner, state.opening_leader, state.pass_dir,
            state.hearts_broken, legal_mask, dom_mask_u8, self.hist_actor_abs,
            self.hist_f0, self.hist_f1, self.hist_f2,
            st.ply_vals[ply], st.ti_vals[ply], st.tl_vals[ply],
            tgt_t, rules_oh, ok_f, ik_f,
            st.arange4, st.arange52, st.slots_52, st.slot_trick_52, st.slot_pos_52,
            self.v13_mode,
        )

        return V4TeacherInputs(
            card_bin=card_bin,
            domain_mask=domain_mask,
            card_played_actor=card_played_actor,
            card_played_trick=card_played_trick,
            card_played_pos=card_played_pos,
            hist_card=self.hist_card,
            hist_actor=hist_actor,
            hist_trick=hist_trick,
            hist_pos=hist_pos,
            hist_flags=hist_flags,
            hist_valid=hist_valid,
            global_feats=global_feats,
            score_ctx=score_ctx,
            legal_mask=legal_mask,
            tactical_24=tactical_24,
            base_u=None,
        )


# ---------------------------------------------------------------------------
# 4. Zero-Leakage PlayOK Human Replay Buffer & Val Benchmark (`--split val`)
# ---------------------------------------------------------------------------


def is_playok_val_hand(hand_uid: str, seed: int = 42, val_frac: float = 0.20) -> bool:
    """Exact mirror of `ml/playok_wild_eval.py --split val` deterministic hand split."""
    h = hashlib.sha256(f"{seed}:{hand_uid}".encode("utf-8")).digest()
    return (int.from_bytes(h[:8], "little") / float(1 << 64)) < val_frac


@dataclass
class PlayOKV4Cache:
    """VRAM-resident PlayOK dataset in exact `V4TeacherInputs` format (zero train/val overlap)."""

    n_hands: int
    hand_uids: tuple[str, ...]
    inp: V4TeacherInputs
    dense_208: torch.Tensor
    sparse_106: torch.Tensor
    owner: torch.Tensor        # [M, 52] int8
    dom_mask: torch.Tensor     # [M, 52] uint8
    qs_free: torch.Tensor      # [M] bool
    trick_idx: torch.Tensor    # [M] uint8
    action: torch.Tensor       # [M] long
    target_u01: torch.Tensor   # [M, 4] float32
    octx_h: torch.Tensor       # [M, 4] uint8
    octx_th: torch.Tensor      # [M] uint8
    octx_cw: torch.Tensor      # [M, 4] bool
    octx_qc: torch.Tensor      # [M] int8
    octx_qb: torch.Tensor      # [M] bool
    hearts_rel: torch.Tensor   # [M, 4] uint8
    queen_rel: torch.Tensor    # [M] long
    scores_rel: torch.Tensor | None = None    # [M, 4] int16
    target_score: torch.Tensor | None = None  # [M] int16
    moon_minus26: torch.Tensor | None = None  # [M] int8 (-1=non-moon, 0=+26 opt, 1=-26 opt)
    _cdf_cache: dict[float, torch.Tensor] = field(default_factory=dict, repr=False)

    def _get_cdf(self, qs_oversample: float) -> torch.Tensor:
        key = round(float(qs_oversample), 4)
        cdf = self._cdf_cache.get(key)
        if cdf is None:
            w = torch.where(self.qs_free, float(qs_oversample), 1.0).float()
            cdf = torch.cumsum(w, dim=0)
            cdf = cdf / cdf[-1].clamp_min(1e-12)
            cdf[-1] = 1.0
            self._cdf_cache[key] = cdf
        return cdf

    def sample(
        self,
        batch_size: int,
        qs_oversample: float = 2.0,
        generator: torch.Generator | None = None,
    ) -> dict[str, Any]:
        M = self.owner.shape[0]
        dev = self.owner.device
        if qs_oversample > 1.0:
            cdf = self._get_cdf(qs_oversample)
            u = torch.rand((batch_size,), device=dev, dtype=torch.float32, generator=generator)
            idx = torch.searchsorted(cdf, u).clamp_(0, M - 1)
        else:
            idx = torch.randint(0, M, (batch_size,), device=dev, generator=generator)
        return {
            "inp": slice_v4_inputs(self.inp, idx),
            "owner": self.owner[idx],
            "dom_mask": self.dom_mask[idx],
            "trick_idx": self.trick_idx[idx],
            "action": self.action[idx],
            "target_u01": self.target_u01[idx],
            "octx_h": self.octx_h[idx],
            "octx_th": self.octx_th[idx],
            "octx_cw": self.octx_cw[idx],
            "octx_qc": self.octx_qc[idx],
            "octx_qb": self.octx_qb[idx],
            "hearts_rel": self.hearts_rel[idx],
            "queen_rel": self.queen_rel[idx],
            "scores_rel": self.scores_rel[idx] if self.scores_rel is not None else None,
            "target_score": self.target_score[idx] if self.target_score is not None else None,
            "moon_minus26": self.moon_minus26[idx] if self.moon_minus26 is not None else None,
        }


def _reconstruct_human_v1_hand(rec: dict[str, Any]) -> tuple[CleanPlayOKHand | None, HumanPassSample | None]:
    """Parse one `ironheart_human_v1` JSONL record (live_bot or spectator) into `CleanPlayOKHand`."""
    tricks = rec.get("completed_tricks")
    if not isinstance(tricks, list) or len(tricks) != 13:
        return None, None
    pdir_str = rec.get("pass_dir")
    if pdir_str not in PASS_DIR_TO_INT:
        return None, None
    pass_dir = PASS_DIR_TO_INT[pdir_str]
    scores = rec.get("start_match_scores")
    if not (isinstance(scores, list) and len(scores) == 4 and all(isinstance(x, int) for x in scores)):
        return None, None
    target_score = int(rec.get("target_score") or 75)

    play_cards: list[int] = []
    play_actors: list[int] = []
    seat_sets = [set(), set(), set(), set()]
    final_hearts = [0, 0, 0, 0]
    final_queen_captor = -1
    final_raw_points = [0, 0, 0, 0]
    opening_leader = -1

    for ti, tr in enumerate(tricks):
        leader = tr.get("leader")
        cards_raw = tr.get("cards")
        if not isinstance(leader, int) or not (0 <= leader < 4) or not isinstance(cards_raw, list) or len(cards_raw) != 4:
            return None, None
        parsed = [parse_card(c) for c in cards_raw]
        if any(c is None for c in parsed):
            return None, None
        cards = [int(c) for c in parsed]
        if ti == 0:
            if cards[0] != TWO_CLUBS_INDEX:
                return None, None
            opening_leader = leader
        lead_suit = cards[0] // 13
        best_pos, best_rank = 0, cards[0] % 13
        t_hearts, t_qs = 0, False
        for pos, c in enumerate(cards):
            actor = (leader + pos) & 3
            play_cards.append(c)
            play_actors.append(actor)
            seat_sets[actor].add(c)
            if c // 13 == 3:
                t_hearts += 1
            if c == QS_INDEX:
                t_qs = True
            if c // 13 == lead_suit and (c % 13) > best_rank:
                best_rank = c % 13
                best_pos = pos
        winner = (leader + best_pos) & 3
        final_hearts[winner] += t_hearts
        final_raw_points[winner] += t_hearts + (13 if t_qs else 0)
        if t_qs:
            final_queen_captor = winner

    if len(set(play_cards)) != 52 or any(len(s) != 13 for s in seat_sets) or final_queen_captor < 0:
        return None, None

    passed_out_s0: tuple[int, ...] = ()
    received_s0: tuple[int, ...] = ()
    pass_sample: HumanPassSample | None = None
    if pass_dir != 3:
        raw_po = rec.get("passed_out_s0") or rec.get("passed_out") or []
        raw_rc = rec.get("received_s0") or rec.get("received") or []
        po = [parse_card(c) for c in raw_po]
        rc = [parse_card(c) for c in raw_rc]
        if len(po) == 3 and len(rc) == 3 and all(c is not None for c in po) and all(c is not None for c in rc):
            po_i = tuple(sorted(int(c) for c in po))
            rc_i = tuple(sorted(int(c) for c in rc))
            recip = RECIP_REL_OF_DIR[pass_dir]
            if (
                recip is not None
                and len(set(po_i)) == 3
                and len(set(rc_i)) == 3
                and set(po_i).issubset(seat_sets[recip])
                and set(rc_i).issubset(seat_sets[0])
            ):
                passed_out_s0 = po_i
                received_s0 = rc_i
                pass_sample = HumanPassSample(
                    pass_dir=pass_dir,
                    received=(rc_i[0], rc_i[1], rc_i[2]),
                    passed_out=(po_i[0], po_i[1], po_i[2]),
                    initial_hand_s0=None,
                    start_match_scores=(scores[0], scores[1], scores[2], scores[3]),
                    target_score=target_score,
                    sender_rating=None,
                    from_complete=True,
                )

    uid = str(rec.get("hand_uid") or "")
    if not uid:
        uid = hashlib.sha256(
            f"{pass_dir}:{scores}:{target_score}:{play_cards}".encode("utf-8")
        ).hexdigest()[:16]

    obj = str(rec.get("objective") or "winner_take_all")
    rules_id = 3 if "winner" in obj else 2
    players = rec.get("players") or []
    opp_r: list[int | None] = [None, None, None]
    for p in players:
        if isinstance(p, dict) and p.get("seat") in (1, 2, 3) and isinstance(p.get("rating"), int):
            opp_r[int(p["seat"]) - 1] = int(p["rating"])
    valid_r = [r for r in opp_r if r is not None]
    hand = CleanPlayOKHand(
        hand_uid=uid,
        raw_id=str(rec.get("room_name") or uid),
        objective=obj,
        rules_id=rules_id,
        target_score=target_score,
        pass_dir=pass_dir,
        start_match_scores=(scores[0], scores[1], scores[2], scores[3]),
        post_pass_hands=tuple(tuple(sorted(s)) for s in seat_sets),  # type: ignore[arg-type]
        initial_hand_s0=None,
        passed_out_s0=passed_out_s0,
        received_s0=received_s0,
        play_cards=tuple(play_cards),
        play_actors=tuple(play_actors),
        opening_leader=opening_leader,
        final_hearts=(final_hearts[0], final_hearts[1], final_hearts[2], final_hearts[3]),
        final_queen_captor=final_queen_captor,
        final_raw_points=(final_raw_points[0], final_raw_points[1], final_raw_points[2], final_raw_points[3]),
        opp_ratings=(opp_r[0], opp_r[1], opp_r[2]),
        mean_opp_rating=(sum(valid_r) / len(valid_r)) if valid_r else None,
    )
    return hand, pass_sample


def load_human_train_jsonl(path: Path) -> tuple[list[CleanPlayOKHand], list[HumanPassSample]]:
    """Load clean hands from either `ironheart_human_v1` JSONL (495 hands) or raw PlayOK live JSONL."""
    first_line = ""
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                first_line = line
                break
    if not first_line:
        return [], []
    probe = json.loads(first_line)
    if probe.get("schema") != "ironheart_human_v1":
        hands, pass_samples, _ = load_clean_playok_hands(path)
        return hands, pass_samples

    hands_out: list[CleanPlayOKHand] = []
    pass_out: list[HumanPassSample] = []
    seen_uids: set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            h, ps = _reconstruct_human_v1_hand(rec)
            if h is None or h.hand_uid in seen_uids:
                continue
            seen_uids.add(h.hand_uid)
            hands_out.append(h)
            if ps is not None:
                pass_out.append(ps)
    return hands_out, pass_out


@torch.no_grad()
def build_playok_v4_cache(
    hands: list[CleanPlayOKHand],
    util_table: GPUUtilityTable,
    device: torch.device,
    *,
    seat0_only: bool,
    v13_mode: bool = False,
) -> PlayOKV4Cache:
    """Replay clean PlayOK hands into exact `V4TeacherInputs` + labels (zero pass leakage!)."""
    N = len(hands)
    state, play_cards, final_hearts, final_queen = build_playok_batch_state(hands, device, rules_id=3)
    tb = _EnvTables.get(device)
    hold_mask = state.pass_dir == 3
    # Spectator non-hold hands have empty passed_out_s0/received_s0 -> treat pass as unknown even on seat 0!
    s0_pass_known = torch.tensor(
        [(h.pass_dir == 3) or (len(h.passed_out_s0) == 3 and len(h.received_s0) == 3) for h in hands],
        device=device,
        dtype=torch.bool,
    )

    # Exact terminal WTA utility for all 4 absolute seats
    raw_pts = torch.tensor([h.final_raw_points for h in hands], device=device, dtype=torch.long)
    term_u_abs = util_table.u01_hand_outcome(
        state.match_scores, raw_pts, target_score=state.target_score, rules_id=3
    )  # [N, 4]
    tgt_per_hand = (
        state.target_score.to(device=device, dtype=torch.int16)
        if isinstance(state.target_score, torch.Tensor)
        else torch.full((N,), int(state.target_score), device=device, dtype=torch.int16)
    )

    # Exact optimal -26 vs +26 moon-choice target per hand (-1 when non-moon, 0 if +26 opt, 1 if -26 opt)
    q_abs = final_queen.long().clamp(0, 3)
    is_moon_hand = final_hearts.gather(1, q_abs.unsqueeze(1)).squeeze(1) >= 13
    q_oh_abs = F.one_hot(q_abs, 4).to(torch.int32)
    ms_i32 = state.match_scores.to(torch.int32)
    s_plus = ms_i32 + (1 - q_oh_abs) * 26
    s_minus = ms_i32 - q_oh_abs * 26
    u_plus_s = util_table.u01_from_scores(s_plus, state.target_score, rules_id=3).gather(1, q_abs.unsqueeze(1)).squeeze(1)
    u_minus_s = util_table.u01_from_scores(s_minus, state.target_score, rules_id=3).gather(1, q_abs.unsqueeze(1)).squeeze(1)
    hand_moon_m26 = torch.where(
        is_moon_hand,
        (u_minus_s > u_plus_s).to(torch.int8),
        torch.full((N,), -1, device=device, dtype=torch.int8),
    )

    inps: list[V4TeacherInputs] = []
    d208_l, s106_l = [], []
    own_l, dom_l, qsf_l, ti_l, act_l, u01_l = [], [], [], [], [], []
    oh_l, oth_l, ocw_l, oqc_l, oqb_l, hr_l, qr_l = [], [], [], [], [], [], []
    sr_l, ts_l, mm26_l = [], [], []

    for ply in range(48):
        ti = ply // 4
        actor = state.current_actor
        act = play_cards[:, ply]
        legal = legal_mask_gpu(state)
        if not legal[state.b_idx, act].all():
            raise RuntimeError(f"Illegal play in PlayOK log at ply={ply}")

        sel_mask = (actor == 0) if seat0_only else torch.ones((N,), device=device, dtype=torch.bool)
        if sel_mask.any():
            d_k, s_k, tac_k, _ = encode_play_obs_gpu(state, seat=None, legal_mask=legal, out_known=True, in_known=True)
            t_k, _ = extract_v4_teacher_inputs_from_state(
                state, seat=None, legal_mask=legal, tactical_24=tac_k, out_known=True, in_known=True, v13_mode=v13_mode
            )
            if not seat0_only or not bool(s0_pass_known.all().item()):
                d_u, s_u, tac_u, _ = encode_play_obs_gpu(
                    state, seat=None, legal_mask=legal, out_known=False, in_known=False
                )
                t_u, _ = extract_v4_teacher_inputs_from_state(
                    state, seat=None, legal_mask=legal, tactical_24=tac_u, out_known=False, in_known=False, v13_mode=v13_mode
                )
                exact_pk = ((actor == 0) & s0_pass_known) | hold_mask
                m1 = exact_pk.unsqueeze(1)
                m2 = exact_pk.unsqueeze(1).unsqueeze(2)
                d_cur = torch.where(m1, d_k, d_u)
                s_cur = torch.where(m1, s_k, s_u)
                t_cur = V4TeacherInputs(
                    card_bin=torch.where(m2, t_k.card_bin, t_u.card_bin),
                    domain_mask=torch.where(m2, t_k.domain_mask, t_u.domain_mask),
                    card_played_actor=t_k.card_played_actor,
                    card_played_trick=t_k.card_played_trick,
                    card_played_pos=t_k.card_played_pos,
                    hist_card=t_k.hist_card,
                    hist_actor=t_k.hist_actor,
                    hist_trick=t_k.hist_trick,
                    hist_pos=t_k.hist_pos,
                    hist_flags=t_k.hist_flags,
                    hist_valid=t_k.hist_valid,
                    global_feats=torch.where(m1, t_k.global_feats, t_u.global_feats),
                    score_ctx=t_k.score_ctx,
                    legal_mask=t_k.legal_mask,
                    tactical_24=torch.where(m2, t_k.tactical_24, t_u.tactical_24),
                    base_u=None,
                )
            else:
                d_cur, s_cur, t_cur = d_k, s_k, t_k

            idx = sel_mask.nonzero(as_tuple=False).ravel()
            my_idx = actor[idx]
            abs_of_rel = (my_idx[:, None] + tb.arange4[None, :]) & 3
            my_hand = state.hands[idx, my_idx]
            unseen = (~my_hand) & (~state.played_bool[idx])
            own = torch.where(
                unseen, (((state.card_owner_abs[idx] - my_idx[:, None].to(torch.int8)) & 3) - 1), -1
            ).to(torch.int8)
            c_sp = s_cur[idx, :52]
            is_dom = (c_sp >= 208) & (c_sp < 572)
            dom_u8 = torch.where(is_dom, c_sp - tb.card_dom_base[None, :], 0).to(torch.uint8)
            qs_dom = dom_u8[:, QS_INDEX].long()
            qs_free = (own[:, QS_INDEX] >= 0) & (
                ((qs_dom & 1) != 0).long() + ((qs_dom & 2) != 0).long() + ((qs_dom & 4) != 0).long() >= 2
            )

            octx = outcome_context_gpu(state, seat=None)
            inps.append(slice_v4_inputs(t_cur, idx))
            d208_l.append(d_cur[idx].to(torch.uint8))
            s106_l.append(s_cur[idx].to(torch.int16))
            own_l.append(own)
            dom_l.append(dom_u8)
            qsf_l.append(qs_free)
            ti_l.append(torch.full((idx.numel(),), ti, device=device, dtype=torch.uint8))
            act_l.append(act[idx])
            u01_l.append(term_u_abs[idx].gather(1, abs_of_rel))
            oh_l.append(octx["h"][idx].to(torch.uint8))
            oth_l.append(octx["table_hearts"][idx].to(torch.uint8))
            ocw_l.append(octx["candidate_w"][idx])
            oqc_l.append(octx["queen_completed"][idx].to(torch.int8))
            oqb_l.append(octx["queen_bundled"][idx])
            hr_l.append(final_hearts[idx].gather(1, abs_of_rel).to(torch.uint8))
            qr_l.append((final_queen[idx] - my_idx) & 3)
            sr_l.append(state.match_scores[idx].gather(1, abs_of_rel).to(torch.int16))
            ts_l.append(tgt_per_hand[idx])
            mm26_l.append(hand_moon_m26[idx])

        step_gpu(state, act)

    return PlayOKV4Cache(
        n_hands=N,
        hand_uids=tuple(h.hand_uid for h in hands),
        inp=concat_v4_inputs(inps),
        dense_208=torch.cat(d208_l, dim=0),
        sparse_106=torch.cat(s106_l, dim=0),
        owner=torch.cat(own_l, dim=0),
        dom_mask=torch.cat(dom_l, dim=0),
        qs_free=torch.cat(qsf_l, dim=0),
        trick_idx=torch.cat(ti_l, dim=0),
        action=torch.cat(act_l, dim=0),
        target_u01=torch.cat(u01_l, dim=0),
        octx_h=torch.cat(oh_l, dim=0),
        octx_th=torch.cat(oth_l, dim=0),
        octx_cw=torch.cat(ocw_l, dim=0),
        octx_qc=torch.cat(oqc_l, dim=0),
        octx_qb=torch.cat(oqb_l, dim=0),
        hearts_rel=torch.cat(hr_l, dim=0),
        queen_rel=torch.cat(qr_l, dim=0),
        scores_rel=torch.cat(sr_l, dim=0),
        target_score=torch.cat(ts_l, dim=0),
        moon_minus26=torch.cat(mm26_l, dim=0),
    )


def load_strict_playok_splits(
    cfg: V12Config,
    util_table: GPUUtilityTable,
    device: torch.device,
    *,
    rank: int = 0,
    world_size: int = 1,
) -> tuple[PlayOKV4Cache | None, PlayOKV4Cache | None, EmpiricalHumanPassModel | None, dict[str, Any]]:
    """Load strictly disjoint PlayOK train (`--human-train-jsonl` or `--split train`) and locked `--split val` caches.

    Enforces ZERO overlap against both `--split val` from `playok_jsonl` and `locked_playok_val_uids.json`.
    When `world_size > 1`, shards both `train_hands` (`rank::world_size`, preventing N-GPU replay overfitting)
    and `val_hands` (`rank::world_size`, enabling distributed N-way evaluation with exact `all_reduce`).
    """
    jsonl_p = Path(cfg.playok_jsonl) if cfg.playok_jsonl else None
    htrain_p = Path(cfg.human_train_jsonl) if cfg.human_train_jsonl else None
    locked_p = Path(cfg.locked_val_uids_json) if cfg.locked_val_uids_json else None

    # Optional pre-calibrated EmpiricalHumanPassModel from human_play_v4_bundle.pt (0.00623 L1 gap!)
    bundle_pass_model: EmpiricalHumanPassModel | None = None
    bundle_pass_gap: float | None = None
    if cfg.human_bundle_path and Path(cfg.human_bundle_path).is_file():
        raw_b = torch.load(cfg.human_bundle_path, map_location="cpu", weights_only=False)
        if "pass_model" in raw_b:
            bundle_pass_model = EmpiricalHumanPassModel.from_dict(raw_b["pass_model"], device=device)
            pfi = raw_b.get("pass_fit_info") or {}
            if "calibrated_l1_gap" in pfi:
                bundle_pass_gap = float(pfi["calibrated_l1_gap"])

    locked_val_uids: set[str] = set()
    if locked_p is not None and locked_p.is_file():
        raw_l = json.loads(locked_p.read_text(encoding="utf-8"))
        locked_val_uids = set(raw_l["val_uids"] if isinstance(raw_l, dict) else raw_l)

    val_hands: list[CleanPlayOKHand] = []
    fallback_train_hands: list[CleanPlayOKHand] = []
    fallback_pass_samples: list[HumanPassSample] = []
    n_total_source_hands = 0
    if jsonl_p is not None and jsonl_p.is_file():
        hands, pass_samples, _ = load_clean_playok_hands(jsonl_p)
        n_total_source_hands = len(hands)
        val_hands = [h for h in hands if is_playok_val_hand(h.hand_uid, cfg.playok_split_seed, cfg.playok_val_frac)]
        fallback_train_hands = [
            h for h in hands if not is_playok_val_hand(h.hand_uid, cfg.playok_split_seed, cfg.playok_val_frac)
        ]
        fallback_pass_samples = pass_samples

    val_uids = {h.hand_uid for h in val_hands}
    forbidden_val_uids = val_uids | locked_val_uids

    train_source = str(jsonl_p) if (jsonl_p is not None and jsonl_p.is_file()) else ""
    if htrain_p is not None and htrain_p.is_file():
        train_hands, train_pass_samples = load_human_train_jsonl(htrain_p)
        train_source = str(htrain_p)
    else:
        train_hands = fallback_train_hands
        val_pass_sigs = {(h.pass_dir, h.received_s0, h.passed_out_s0) for h in val_hands if h.received_s0}
        train_pass_samples = [
            ps for ps in fallback_pass_samples if (ps.pass_dir, ps.received, ps.passed_out) not in val_pass_sigs
        ]

    if not train_hands and not val_hands:
        return None, None, bundle_pass_model, {"playok_loaded": False}

    # Global zero-leakage assertion BEFORE any rank sharding!
    train_uids = {h.hand_uid for h in train_hands}
    overlap = train_uids & forbidden_val_uids
    if overlap:
        raise RuntimeError(
            f"LEAKAGE DETECTED: {len(overlap)} overlapping hands between train ({train_source}) "
            f"and locked/val benchmark ({sorted(overlap)[:5]})!"
        )

    if bundle_pass_model is not None:
        pass_model = bundle_pass_model
        pass_fit_gap = bundle_pass_gap if bundle_pass_gap is not None else -1.0
        pass_source = str(cfg.human_bundle_path)
    elif train_pass_samples:
        pass_model, pass_fit_info = fit_empirical_human_pass_model(
            train_pass_samples, device=device, sim_deals=1024
        )
        pass_fit_gap = float(pass_fit_info["calibrated_l1_gap"])
        pass_source = train_source
    else:
        pass_model = None
        pass_fit_gap = -1.0
        pass_source = "synth"

    # Rank-shard train_hands (Bug #6: avoids N× PlayOK overfitting on 4x/8x DDP) & val_hands (Bug #5: N× faster eval)
    ws = max(1, int(world_size))
    rk = max(0, int(rank))
    if ws > 1 and len(train_hands) >= ws:
        train_hands_local = train_hands[rk::ws]
        train_sharded = True
    else:
        train_hands_local = train_hands
        train_sharded = False

    if ws > 1:
        val_hands_local = val_hands[rk::ws]
        val_sharded = True
    else:
        val_hands_local = val_hands
        val_sharded = False

    train_cache = (
        build_playok_v4_cache(train_hands_local, util_table, device, seat0_only=False, v13_mode=cfg.v13_mode)
        if train_hands_local
        else None
    )
    val_cache = (
        build_playok_v4_cache(val_hands_local, util_table, device, seat0_only=True, v13_mode=cfg.v13_mode)
        if val_hands_local
        else None
    )
    val_sig = hashlib.sha256(",".join(sorted(val_uids)).encode()).hexdigest()[:12]

    info = {
        "playok_loaded": True,
        "val_source_jsonl": str(jsonl_p) if jsonl_p else "",
        "train_source_jsonl": train_source,
        "locked_val_uids_count": len(locked_val_uids),
        "n_total_val_source_hands": n_total_source_hands,
        "n_train_hands": len(train_hands),
        "n_train_hands_rank": len(train_hands_local),
        "playok_train_sharded": train_sharded,
        "n_val_hands": len(val_hands),
        "n_val_hands_rank": len(val_hands_local),
        "playok_val_sharded": val_sharded,
        "n_train_states": int(train_cache.owner.shape[0]) if train_cache is not None else 0,
        "n_val_states": int(val_cache.owner.shape[0]) if val_cache is not None else 0,
        "train_val_overlap": 0,
        "val_uids_sha256_12": val_sig,
        "n_train_pass_samples": len(train_pass_samples),
        "pass_model_source": pass_source,
        "pass_fit_l1_gap": round(pass_fit_gap, 5),
    }
    return train_cache, val_cache, pass_model, info


# ---------------------------------------------------------------------------
# 5. Opponent Zoo: League Pool + Perturbed Empirical Human-Meta Passer
# ---------------------------------------------------------------------------


def sample_perturbed_human_passes(
    pass_model: EmpiricalHumanPassModel | None,
    pre_hands: torch.Tensor,
    pass_dir: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample diverse Human-Meta passes with 3 style sub-cohorts (tight / empirical / wild void-seeking)."""
    B = pre_hands.shape[0]
    if pass_model is None or B == 0:
        return human_meta_pass_gpu(pre_hands)
    dev = pre_hands.device
    out = torch.empty((B, 4, 3), device=dev, dtype=torch.long)
    c1 = B // 3
    c2 = (2 * B) // 3
    specs = (
        (slice(0, c1), 0.75, 0.75),       # tight / conservative PlayOK humans
        (slice(c1, c2), 1.00, 1.00),      # exact empirical PlayOK distribution
        (slice(c2, B), 1.30, 1.35),       # chaotic / aggressive void-seeking PlayOK humans
    )
    orig_noise = pass_model.noise_scale
    orig_corr = pass_model.suit_corr_scale
    try:
        for sl, n_mul, c_mul in specs:
            if sl.stop <= sl.start:
                continue
            pass_model.noise_scale = orig_noise * n_mul
            pass_model.suit_corr_scale = orig_corr * c_mul
            out[sl] = pass_model.sample(pre_hands[sl], pass_dir[sl], generator=generator)
    finally:
        pass_model.noise_scale = orig_noise
        pass_model.suit_corr_scale = orig_corr
    return out


class LeaguePool:
    """Ring buffer of frozen historical Transformer checkpoints (Fictitious / PFSP Self-Play).

    Uses pinned host memory with `non_blocking=True` async GPU->CPU copies (synchronized via a
    per-snapshot CUDA event before consumption) and supports checkpoint persistence across resumes.
    """

    def __init__(self, max_size: int = 6, *, store_bf16: bool = True, pfsp_beta: float = 0.0):
        self.max_size = max(1, int(max_size))
        self.store_bf16 = bool(store_bf16)
        self.pfsp = PFSPPoolTracker(self.max_size, beta=float(pfsp_beta))
        self._snapshots: deque[tuple[dict[str, torch.Tensor], torch.cuda.Event | None]] = deque(maxlen=self.max_size)
        self._shadow: nn.Module | None = None
        self._shadow_run: nn.Module | None = None

    def __len__(self) -> int:
        return len(self._snapshots)

    @torch.no_grad()
    def push(self, model: nn.Module) -> None:
        raw = _unwrap_model(model)
        sd: dict[str, torch.Tensor] = {}
        has_cuda = False
        for k, v in raw.state_dict().items():
            src = _detach_plain_tensor(v)
            dst_dtype = torch.bfloat16 if (self.store_bf16 and src.is_floating_point()) else src.dtype
            if src.is_cuda:
                has_cuda = True
                src_cast = src if src.dtype == dst_dtype else src.to(dtype=dst_dtype)
                try:
                    buf = torch.empty(src_cast.shape, dtype=dst_dtype, device="cpu", pin_memory=True)
                    buf.copy_(src_cast, non_blocking=True)
                except RuntimeError:
                    buf = src_cast.to("cpu", non_blocking=False).clone()
                sd[k] = buf
            else:
                sd[k] = src.to(device="cpu", dtype=dst_dtype).clone()
        ev: torch.cuda.Event | None = None
        if has_cuda:
            ev = torch.cuda.Event()
            ev.record()
        self._snapshots.append((sd, ev))
        self.pfsp.on_push()

    def record_outcome(self, learner_u: float) -> None:
        """Update PFSP win-rate EMA for the most recently sampled league opponent."""
        if self.pfsp.last_sampled_idx >= 0 and len(self._snapshots) > 0:
            self.pfsp.sync_len(len(self._snapshots))
            self.pfsp.update(self.pfsp.last_sampled_idx, learner_u)

    @torch.no_grad()
    def state_dict(self) -> list[dict[str, torch.Tensor]]:
        """Serialize league snapshots for checkpoint persistence (synchronizes any pending D2H copy)."""
        out: list[dict[str, torch.Tensor]] = []
        for sd, ev in self._snapshots:
            if ev is not None:
                ev.synchronize()
            out.append({k: v.detach().cpu().clone() for k, v in sd.items()})
        return out

    @torch.no_grad()
    def load_state_dict(self, snaps: list[dict[str, torch.Tensor]] | None) -> int:
        """Restore league snapshots from a checkpoint; returns number of restored snapshots."""
        self._snapshots.clear()
        if not snaps:
            self.pfsp.sync_len(0)
            return 0
        for sd in snaps[-self.max_size :]:
            if isinstance(sd, dict) and sd:
                self._snapshots.append(({k: v.detach().cpu().clone() for k, v in sd.items()}, None))
        self.pfsp.sync_len(len(self._snapshots))
        return len(self._snapshots)

    @torch.no_grad()
    def _ensure_shadow(
        self,
        template_model: nn.Module,
        device: torch.device,
        *,
        compile_shadow: bool = True,
    ) -> nn.Module:
        if self._shadow is None:
            raw = _unwrap_model(template_model)
            self._shadow = copy.deepcopy(raw).to(device).eval()
            self._shadow.requires_grad_(False)
            wrapped: nn.Module = _PolicyOnlyWrapper(self._shadow)
            if compile_shadow and device.type == "cuda":
                try:
                    wrapped = torch.compile(wrapped, dynamic=False)
                except Exception as exc:
                    print(f"[v12] league shadow compile fallback to eager: {exc}", flush=True)
            self._shadow_run = wrapped
        assert self._shadow_run is not None
        return self._shadow_run

    @torch.no_grad()
    def prewarm_shadow(
        self,
        template_model: nn.Module,
        device: torch.device,
        sample_inp: V4TeacherInputs,
        amp_dtype: torch.dtype | None,
        *,
        compile_shadow: bool = True,
    ) -> None:
        shadow_run = self._ensure_shadow(template_model, device, compile_shadow=compile_shadow)
        ac_ctx = (
            torch.amp.autocast("cuda", dtype=amp_dtype)
            if (amp_dtype is not None and device.type == "cuda")
            else nullcontext()
        )
        with ac_ctx:
            _ = shadow_run(sample_inp)

    def load_random_into_shadow(
        self,
        template_model: nn.Module,
        device: torch.device,
        rng: np.random.Generator,
        *,
        compile_shadow: bool = True,
    ) -> nn.Module | None:
        if not self._snapshots:
            return None
        shadow_run = self._ensure_shadow(template_model, device, compile_shadow=compile_shadow)
        idx = self.pfsp.sample_index(len(self._snapshots), rng)
        sd, ev = self._snapshots[idx]
        if ev is not None:
            ev.synchronize()
        assert self._shadow is not None
        self._shadow.load_state_dict(sd, strict=True)
        self._shadow.eval()
        return shadow_run


# ---------------------------------------------------------------------------
# 6. Online GPU Rollout Collector (Self-Play + League + Human-Meta Zoo)
# ---------------------------------------------------------------------------


def _sample_gumbel_cat(
    logits: torch.Tensor,
    legal_mask: torch.Tensor,
    temp: float | torch.Tensor = 1.0,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    if isinstance(temp, torch.Tensor):
        inv_t = 1.0 / temp.float().clamp_min(1e-4).unsqueeze(1)
    else:
        inv_t = 1.0 / max(1e-4, float(temp))
    scaled = logits.float() * inv_t
    logp = F.log_softmax(scaled.masked_fill(~legal_mask, -1e9), dim=1)
    u = torch.empty_like(logp).uniform_(1e-6, 1.0 - 1e-6, generator=generator)
    g = -torch.log(-torch.log(u))
    act = (logp + g).masked_fill(~legal_mask, -1e9).argmax(dim=1)
    act_logp = logp.gather(1, act.unsqueeze(1)).squeeze(1)
    return act, act_logp


@torch.no_grad()
def _choose_passes_with_net(
    pass_net: nn.Module,
    pre_hands: torch.Tensor,
    pass_dir: torch.Tensor,
    match_scores: torch.Tensor,
    target_score: int | torch.Tensor,
    rules_id: int,
    explore_eps: float = 0.12,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    B = pre_hands.shape[0]
    dev = pre_hands.device
    tb = _EnvTables.get(dev)
    p_rid = int(getattr(pass_net, "ihbn_rules_id", 2))
    chosen = torch.zeros((B, 4, 3), device=dev, dtype=torch.long)
    for seat in range(4):
        h52, g54, hc13 = encode_pass_obs_gpu(
            pre_hands, seat, pass_dir, match_scores, target_score=target_score, rules_id=p_rid
        )
        scores = pass_net(h52, g54, hc13, pass_dir).float()
        if explore_eps > 0.0:
            u = torch.empty_like(scores).uniform_(1e-6, 1.0 - 1e-6, generator=generator)
            noisy = scores + (-torch.log(-torch.log(u))) * 0.04
            use_n = (
                torch.empty((B,), device=dev, dtype=torch.float32).uniform_(0.0, 1.0, generator=generator) < explore_eps
            ).unsqueeze(1)
            scores = torch.where(use_n, noisy, scores)
        best_tri = scores.argmax(dim=1)
        chosen[:, seat, :] = hc13.gather(1, tb.triples[best_tri])
    return chosen


class _FastPlayNetPolicyWrapper(nn.Module):
    """Compiled policy-only wrapper for frozen PlayNetGPU (`play_v10` / `human_play`) in BF16."""

    def __init__(self, net: nn.Module):
        super().__init__()
        self.net = copy.deepcopy(net).eval()
        self.net.requires_grad_(False)
        # Weights are already exact dequantized q * scale from IHBN; disable FP32 fake-quant activation overhead.
        if hasattr(self.net, "qat"):
            self.net.qat = False

    def forward(self, dense_208: torch.Tensor, sparse_106: torch.Tensor, tactical_24: torch.Tensor) -> torch.Tensor:
        pol, _ = self.net(dense_208, sparse_106, tactical_24, policy_only=True)
        return pol


class OnlineZooRolloutEngine:
    """Zero-sync, compiled BF16 GPU rollout collector blending Self-Play, PFSP League, Human-Clone Zoo, & Exploiter."""

    def __init__(
        self,
        cfg: V12Config,
        util_table: GPUUtilityTable,
        play_v10: nn.Module,
        pass_v10: nn.Module,
        human_play: nn.Module | None,
        human_pass: EmpiricalHumanPassModel | None,
        device: torch.device,
    ):
        self.cfg = cfg
        self.util_table = util_table
        self.play_v10 = play_v10
        self.pass_v10 = pass_v10
        self.human_play = human_play
        self.human_pass = human_pass
        self.device = device
        self.v13_mode = bool(cfg.v13_mode)
        self.cohort_oracle = bool(cfg.cohort_oracle)
        self.oracle_in_dim = ORACLE_DIM + ORACLE_COHORT_DIM if self.cohort_oracle else ORACLE_DIM
        self.v10_rid = int(getattr(play_v10, "ihbn_rules_id", cfg.rules_id))
        self.hp_rid = int(getattr(human_play, "ihbn_rules_id", cfg.rules_id)) if human_play is not None else cfg.rules_id

        # Rebalance cohort fractions cleanly when v13 `--human-zoo-frac` is set
        fs, fl, fh, fe = rebalance_cohort_fractions(
            cfg.frac_self,
            cfg.frac_league,
            cfg.frac_human,
            cfg.frac_heur,
            human_zoo_frac=cfg.human_zoo_frac,
        )
        self.effective_fracs = (fs, fl, fh, fe)
        hp_paths = tuple(p.strip() for p in cfg.human_play_paths.split(",") if p.strip())
        hpass_paths = tuple(p.strip() for p in cfg.human_pass_paths.split(",") if p.strip())
        self.use_v13_human_zoo = bool(cfg.human_zoo_frac > 0.0 or hp_paths or hpass_paths)

        # Precompute static cohort slices & `[B, 4]` learner seat mask (1v3 + 2v2, zero CPU sync!)
        B = cfg.batch_games
        self.seat_layout: SeatLayout = build_seat_layout(
            B,
            fs,
            fl,
            fh,
            fe,
            device,
            mixed_2v2_frac=(cfg.human_zoo_mixed_frac if self.use_v13_human_zoo else 0.0),
        )
        self.n_self = self.seat_layout.n_self
        self.n_league = self.seat_layout.n_league
        self.n_human = self.seat_layout.n_human
        self.n_heur = self.seat_layout.n_heur
        self.league_sl = self.seat_layout.league_sl
        self.human_sl = self.seat_layout.human_sl
        self.heur_sl = self.seat_layout.heur_sl
        cohort_oh = torch.zeros((B, 4), device=device, dtype=torch.float16)
        if self.n_self > 0:
            cohort_oh[: self.n_self, 0] = 1.0
        if self.n_league > 0:
            cohort_oh[self.league_sl, 1] = 1.0
        if self.n_human > 0:
            cohort_oh[self.human_sl, 2] = 1.0
        if self.n_heur > 0:
            cohort_oh[self.heur_sl, 3] = 1.0
        self._cohort_oh = cohort_oh
        self._use_hm_heur = (
            (torch.arange(self.n_human, device=device) >= int(self.n_human * 0.85))
            if self.n_human >= 8
            else None
        )
        self._use_heur_mask = (
            (torch.arange(self.n_heur, device=device) >= (self.n_heur // 2))
            if self.n_heur > 0
            else None
        )

        # Branchless static-shape topk packing for learner_fwd (adapts cleanly to 1v3 + 2v2 mixed tables!)
        exp_lrn = self.seat_layout.expected_learner_frac * B
        n_zoo = max(1, B - self.n_self)
        est_lrn_k = int(math.ceil(exp_lrn + 8.0 * math.sqrt(n_zoo * 0.25)))
        packed_k = min(B, ((est_lrn_k + 63) // 64) * 64)
        self.rollout_lrn_k: int = packed_k if (B >= 256 and packed_k <= int(B * 0.88)) else B
        self._tgt_buf = torch.full((B, 1), float(cfg.target_score), device=device, dtype=torch.float32)

        # Fast rollout wrappers for frozen opponents
        self.play_v10_run: nn.Module = _FastPlayNetPolicyWrapper(play_v10).to(device)
        self.human_play_run: nn.Module | None = (
            _FastPlayNetPolicyWrapper(human_play).to(device)
            if (human_play is not None and not self.use_v13_human_zoo)
            else None
        )

        # Cached compiled policy-only learner & EMA-magnet wrappers
        self._rollout_learner_id: int | None = None
        self._rollout_learner_run: nn.Module | None = None
        self._rollout_magnet_id: int | None = None
        self._rollout_magnet_run: nn.Module | None = None

        # Compile pure-tensor env step, rollout encoder, V4 extractor, & frozen opponent nets
        self.step_core = _step_core
        self.encode_core = _encode_rollout_step_core
        self.heur_core = _heuristic_play_core
        self.extract_v4_core = _extract_v4_step_core
        self.sample_core = _sample_gumbel_cat
        if cfg.compile_env and device.type == "cuda":
            try:
                self.step_core = torch.compile(_step_core, fullgraph=True, dynamic=False)
                self.encode_core = torch.compile(_encode_rollout_step_core, fullgraph=True, dynamic=False)
                self.heur_core = torch.compile(_heuristic_play_core, fullgraph=True, dynamic=False)
                self.extract_v4_core = torch.compile(_extract_v4_step_core, fullgraph=True, dynamic=False)
                self.play_v10_run = torch.compile(self.play_v10_run, dynamic=False)
                if self.human_play_run is not None:
                    self.human_play_run = torch.compile(self.human_play_run, dynamic=False)
            except Exception as exc:
                print(f"[v12] env compile fallback to eager: {exc}", flush=True)

        # Optional v13 GPU-batched multi-clone Human-Clone Zoo (compiled BF16, zero CPU sync!)
        self.v13_human_zoo: GPUHumanCloneZoo | None = None
        if self.use_v13_human_zoo and self.n_human > 0:
            v13_cfg = V13LeagueConfig(
                human_zoo_frac=fh,
                mixed_2v2_frac=cfg.human_zoo_mixed_frac,
                human_play_paths=hp_paths,
                human_pass_paths=hpass_paths,
                neural_pass_mix_frac=cfg.human_neural_pass_frac,
                temp_min=cfg.human_temp_min,
                temp_max=cfg.human_temp_max,
                aggression_frac=cfg.human_aggression_frac,
                aggression_scale=cfg.human_aggression_scale,
                human_heur_frac=cfg.human_heur_frac,
                pfsp_beta=cfg.pfsp_beta,
            )
            self.v13_human_zoo = GPUHumanCloneZoo.from_paths(
                self.n_human,
                cfg.rules_id,
                device,
                cfg=v13_cfg,
                default_human_play=human_play,
                human_pass_empirical=human_pass,
                compile_models=cfg.compile_env,
                heur_core=self.heur_core,
            )

    def _get_rollout_learner(self, learner_raw: nn.Module) -> nn.Module:
        lid = id(learner_raw)
        if self._rollout_learner_id != lid or self._rollout_learner_run is None:
            wrapped: nn.Module = _PolicyOnlyWrapper(learner_raw)
            if self.cfg.compile_env and self.device.type == "cuda":
                try:
                    wrapped = torch.compile(wrapped, dynamic=False)
                except Exception as exc:
                    print(f"[v12] rollout learner compile fallback to eager: {exc}", flush=True)
            self._rollout_learner_id = lid
            self._rollout_learner_run = wrapped
        return self._rollout_learner_run

    def _get_rollout_magnet(self, magnet_raw: nn.Module | None) -> nn.Module | None:
        if magnet_raw is None:
            return None
        mid = id(magnet_raw)
        if self._rollout_magnet_id != mid or self._rollout_magnet_run is None:
            wrapped: nn.Module = _PolicyOnlyWrapper(magnet_raw)
            if self.cfg.compile_env and self.device.type == "cuda":
                try:
                    wrapped = torch.compile(wrapped, dynamic=False)
                except Exception as exc:
                    print(f"[v12] rollout magnet compile fallback to eager: {exc}", flush=True)
            self._rollout_magnet_id = mid
            self._rollout_magnet_run = wrapped
        return self._rollout_magnet_run

    @torch.no_grad()
    def collect(
        self,
        learner_model: nn.Module,
        oracle_critic: OracleCriticGPU | None,
        league_shadow: nn.Module | None,
        *,
        amp_dtype: torch.dtype | None,
        generator: torch.Generator | None = None,
        profile: bool = False,
        async_mode: bool = False,
        ema_magnet: nn.Module | None = None,
    ) -> dict[str, Any]:
        cfg = self.cfg
        B = cfg.batch_games
        dev = self.device
        tb = _EnvTables.get(dev)
        b_idx = tb.get_b_idx(B)
        t0 = time.perf_counter()

        use_prof = bool(profile and dev.type == "cuda")
        prof_ms: dict[str, float] = {
            "deal_pass": 0.0,
            "env_encode": 0.0,
            "v4_extract": 0.0,
            "v10_fwd": 0.0,
            "learner_fwd": 0.0,
            "opp_fwd": 0.0,
            "buf_step": 0.0,
            "gae_post": 0.0,
        }
        ev_pairs: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []

        def _mark() -> torch.cuda.Event | None:
            if not use_prof:
                return None
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            return ev

        def _rec(name: str, ev0: torch.cuda.Event | None) -> torch.cuda.Event | None:
            if not use_prof or ev0 is None:
                return None
            ev1 = torch.cuda.Event(enable_timing=True)
            ev1.record()
            ev_pairs.append((name, ev0, ev1))
            return ev1

        learner_raw = _unwrap_model(learner_model)
        learner_raw.eval()
        rollout_learner = self._get_rollout_learner(learner_raw)

        use_multistep_rnad = float(cfg.multistep_rnad_eta) > 0.0
        rollout_magnet: nn.Module | None = None
        if use_multistep_rnad and ema_magnet is not None:
            mag_raw = _unwrap_model(ema_magnet)
            mag_raw.eval()
            rollout_magnet = self._get_rollout_magnet(mag_raw)

        ev_dp0 = _mark()

        # 1. Deal hands & contiguous opponent-zoo cohorts (static slices -> zero-copy views!)
        hand_target: int | torch.Tensor = (
            sample_mixed_target_scores_gpu(B, dev, generator=generator)
            if cfg.mixed_targets
            else cfg.target_score
        )
        tgt_buf_cur = (
            hand_target.to(device=dev, dtype=torch.float32).view(B, 1)
            if isinstance(hand_target, torch.Tensor)
            else self._tgt_buf
        )
        pre_hands, pass_dir, match_scores = deal_hands_gpu(
            B, dev, rules_id=cfg.rules_id, target_score=hand_target, generator=generator
        )
        n_self = self.n_self
        n_league = self.n_league
        n_human = self.n_human
        league_sl = self.league_sl
        human_sl = self.human_sl
        heur_sl = self.heur_sl
        learner_seat_mask = self.seat_layout.learner_seat_mask  # [B, 4] bool

        # 2. Choose passes per cohort (preserves learner passer on 2v2 learner seats!)
        chosen_passes = _choose_passes_with_net(
            self.pass_v10,
            pre_hands,
            pass_dir,
            match_scores,
            hand_target,
            cfg.rules_id,
            explore_eps=0.12,
            generator=generator,
        )
        if n_human > 0:
            if self.v13_human_zoo is not None:
                self.v13_human_zoo.sample_hand_profiles(generator=generator)
                human_tgt = hand_target[human_sl] if isinstance(hand_target, torch.Tensor) else hand_target
                hp = self.v13_human_zoo.sample_passes(
                    pre_hands[human_sl],
                    pass_dir[human_sl],
                    match_scores[human_sl],
                    human_tgt,
                    generator=generator,
                )
                hum_opp_mask = (~learner_seat_mask[human_sl]).unsqueeze(-1)
                chosen_passes[human_sl] = torch.where(hum_opp_mask, hp, chosen_passes[human_sl])
            else:
                hp = sample_perturbed_human_passes(
                    self.human_pass, pre_hands[human_sl], pass_dir[human_sl], generator=generator
                )
                chosen_passes[human_sl, 1:] = hp[:, 1:]
        if self.n_heur > 0:
            mid_h = (heur_sl.start + heur_sl.stop) // 2
            if heur_sl.stop > mid_h:
                gp = heuristic_pass_gpu(pre_hands[mid_h : heur_sl.stop], pass_dir[mid_h : heur_sl.stop])
                chosen_passes[mid_h : heur_sl.stop, 1:] = gp[:, 1:]

        state = apply_passes_gpu(
            pre_hands, pass_dir, chosen_passes, match_scores,
            rules_id=cfg.rules_id, target_score=hand_target,
        )
        tracker = _IncrementalV4Tracker(B, dev, extract_core=self.extract_v4_core, v13_mode=self.v13_mode)

        # Random pass-visibility masking (e.g. 15% in v13 -> matches PlayOK spectator/unknown-pass states!)
        if float(cfg.pass_mask_frac) > 0.0:
            pass_vis_known: bool | torch.Tensor = (
                torch.rand((B,), device=dev, generator=generator) >= float(cfg.pass_mask_frac)
            ) | (state.pass_dir == 3)
        else:
            pass_vis_known = True

        pass_features = oracle_pass_features(state)
        precomputed_u = precompute_oracle_hand_baselines(
            state.match_scores, self.util_table, target_score=hand_target, rules_id=cfg.rules_id
        )
        u_live_buf = precomputed_u[0].clone()

        human_temps = torch.empty((max(1, n_human),), device=dev, dtype=torch.float32)
        if n_human > 0 and self.v13_human_zoo is None:
            human_temps.uniform_(cfg.human_temp_min, cfg.human_temp_max, generator=generator)

        heur_view = state.batch_view(heur_sl) if self.n_heur > 0 else None
        human_view = state.batch_view(human_sl) if n_human > 0 else None

        # 3. Compact trajectory buffers for plies 0..47 (48 plies; trick 12 plies 48..51 are 1-card forced)
        P = 48
        buf_card_bin = torch.empty((P, B, 52, 7), device=dev, dtype=torch.uint8)
        buf_dom_bool = torch.empty((P, B, 52, 3), device=dev, dtype=torch.bool)
        buf_c_act = torch.empty((P, B, 52), device=dev, dtype=torch.uint8)
        buf_c_trk = torch.empty((P, B, 52), device=dev, dtype=torch.uint8)
        buf_c_pos = torch.empty((P, B, 52), device=dev, dtype=torch.uint8)
        buf_h_card = torch.empty((P, B, 52), device=dev, dtype=torch.uint8)
        buf_h_act = torch.empty((P, B, 52), device=dev, dtype=torch.uint8)
        buf_h_trk = torch.empty((P, B, 52), device=dev, dtype=torch.uint8)
        buf_h_pos = torch.empty((P, B, 52), device=dev, dtype=torch.uint8)
        buf_h_flags = torch.empty((P, B, 52, 4), device=dev, dtype=torch.float16)
        buf_h_valid = torch.empty((P, B, 52), device=dev, dtype=torch.bool)
        buf_gfeats = torch.empty((P, B, 66), device=dev, dtype=torch.float16)
        buf_sctx = torch.empty((P, B, 16), device=dev, dtype=torch.float16)
        buf_legal = torch.empty((P, B, 52), device=dev, dtype=torch.bool)
        buf_tac_bits = torch.empty((P, B, 52), device=dev, dtype=torch.int32)

        buf_oracle_x = (
            torch.empty((P, B, self.oracle_in_dim), device=dev, dtype=torch.float16)
            if oracle_critic is not None
            else None
        )
        buf_action = torch.empty((P, B), device=dev, dtype=torch.long)
        buf_actor = torch.empty((P, B), device=dev, dtype=torch.long)
        buf_is_learner = torch.empty((P, B), device=dev, dtype=torch.bool)
        buf_logp_old = torch.empty((P, B), device=dev, dtype=torch.float32)
        buf_logp_mag = torch.zeros((P, B), device=dev, dtype=torch.float32) if use_multistep_rnad else None
        buf_anchor_logp = torch.empty((P, B, 52), device=dev, dtype=torch.float16)
        buf_v10_pol = torch.empty((P, B, 52), device=dev, dtype=torch.float16)

        buf_owner = torch.empty((P, B, 52), device=dev, dtype=torch.int8)
        buf_dom_u8 = torch.empty((P, B, 52), device=dev, dtype=torch.uint8)
        buf_ctx_h = torch.empty((P, B, 4), device=dev, dtype=torch.uint8)
        buf_ctx_th = torch.empty((P, B), device=dev, dtype=torch.uint8)
        buf_ctx_cw = torch.empty((P, B, 4), device=dev, dtype=torch.bool)
        buf_ctx_qc = torch.empty((P, B), device=dev, dtype=torch.int8)
        buf_ctx_qb = torch.empty((P, B), device=dev, dtype=torch.bool)
        buf_scores_rel = torch.empty((P, B, 4), device=dev, dtype=torch.int16)
        buf_trick_idx = torch.empty((P, B), device=dev, dtype=torch.uint8)

        _rec("deal_pass", ev_dp0)

        ac_ctx = torch.amp.autocast(device_type=dev.type, dtype=amp_dtype) if amp_dtype is not None else nullcontext()
        sparse_dtype = torch.int32 if dev.type == "cuda" else torch.long
        inv_explore_t = 1.0 / max(1e-4, float(cfg.explore_temp))

        for step in range(52):
            if step > 0 and (step & 3) == 0:
                u_live_buf.copy_(
                    self.util_table.u01_from_scores(
                        state.match_scores.to(torch.int32) + state.hand_points.to(torch.int32),
                        hand_target,
                        cfg.rules_id,
                    )
                )
            actor = state.current_actor
            forced = step == 0 or step >= 48

            if step >= 48:
                legal = legal_mask_gpu(state)
                act = legal.long().argmax(dim=1)
                step_gpu(state, act, core=self.step_core)
                continue

            ev_s0 = _mark()
            legal, dense_208, sparse_106, tactical_24, tac_bits, oracle_x, octx, owner_lbl, dom_u8 = (
                encode_rollout_step_gpu(
                    state,
                    out_known=pass_vis_known,
                    in_known=pass_vis_known,
                    tactical_dtype=torch.float32,
                    return_tactical_bits=True,
                    unpack_tactical=True,
                    util_table=self.util_table,
                    precomputed_u=precomputed_u,
                    pass_features=pass_features,
                    u_live_abs=u_live_buf,
                    oracle_dtype=torch.float16,
                    sparse_dtype=sparse_dtype,
                    core=self.encode_core,
                )
            )
            ev_s1 = _rec("env_encode", ev_s0)

            v4_in = tracker.extract_step(
                state,
                legal,
                tactical_24,
                dom_u8,
                out_known=pass_vis_known,
                in_known=pass_vis_known,
                tgt_buf=tgt_buf_cur,
            )
            is_learner = learner_seat_mask[b_idx, actor]
            ev_s2 = _rec("v4_extract", ev_s1)

            # Fast compiled BF16 v10 policy (anchor + distillation + champ/fallback opponent)
            sp_v10 = (
                sparse_106
                if self.v10_rid == cfg.rules_id
                else sparse_for_rules_id(sparse_106.long(), self.v10_rid, cfg.rules_id).to(sparse_dtype)
            )
            with ac_ctx:
                v10_pol = self.play_v10_run(dense_208, sp_v10, tactical_24)
            v10_pol_f = v10_pol.float()
            anc_logp = F.log_softmax(
                (v10_pol_f * inv_explore_t).masked_fill(~legal, -1e9), dim=1
            ).masked_fill(~legal, 0.0)
            ev_s3 = _rec("v10_fwd", ev_s2)

            if forced:
                act = legal.long().argmax(dim=1)
                logp_old = torch.zeros((B,), device=dev, dtype=torch.float32)
                logp_mag = torch.zeros((B,), device=dev, dtype=torch.float32) if buf_logp_mag is not None else None
                is_lrn_dec = torch.zeros((B,), device=dev, dtype=torch.bool)
                ev_s5 = _mark()
            else:
                # 1. Static-shape compiled BF16 learner forward (ZERO .nonzero() sync!)
                if self.rollout_lrn_k < B:
                    _, lrn_idx = torch.topk(is_learner.to(torch.int8), k=self.rollout_lrn_k, sorted=False)
                    v4_sub = slice_v4_inputs(v4_in, lrn_idx)
                    leg_sub = legal[lrn_idx]
                    with ac_ctx:
                        lrn_logits_sub = rollout_learner(v4_sub)
                    a_sub, lp_sub = _sample_gumbel_cat(
                        lrn_logits_sub, leg_sub, temp=cfg.explore_temp, generator=generator
                    )
                    a_lrn = v10_pol_f.masked_fill(~legal, -1e9).argmax(dim=1)
                    a_lrn.scatter_(0, lrn_idx, a_sub)
                    logp_old = torch.zeros((B,), device=dev, dtype=torch.float32)
                    logp_old.scatter_(0, lrn_idx, lp_sub)
                    packed_m = torch.zeros((B,), device=dev, dtype=torch.bool)
                    packed_m.scatter_(0, lrn_idx, True)
                    logp_old = torch.where(is_learner & packed_m, logp_old, torch.zeros_like(logp_old))
                    act = a_lrn.clone()
                    is_lrn_dec = is_learner & packed_m & (legal.sum(dim=1) > 1)
                    if buf_logp_mag is not None:
                        if rollout_magnet is not None:
                            with ac_ctx:
                                mag_logits_sub = rollout_magnet(v4_sub)
                            mag_lp_all = F.log_softmax(
                                (mag_logits_sub.float() * inv_explore_t).masked_fill(~leg_sub, -1e9), dim=1
                            )
                            mag_lp_sub = mag_lp_all.gather(1, a_sub.unsqueeze(1)).squeeze(1)
                            logp_mag = torch.zeros((B,), device=dev, dtype=torch.float32)
                            logp_mag.scatter_(0, lrn_idx, mag_lp_sub)
                            logp_mag = torch.where(is_lrn_dec, logp_mag, torch.zeros_like(logp_mag))
                        else:
                            logp_mag = torch.where(
                                is_lrn_dec,
                                anc_logp.gather(1, a_lrn.unsqueeze(1)).squeeze(1),
                                torch.zeros((B,), device=dev, dtype=torch.float32),
                            )
                    else:
                        logp_mag = None
                else:
                    with ac_ctx:
                        lrn_logits = rollout_learner(v4_in)
                    a_lrn, lp_lrn = _sample_gumbel_cat(
                        lrn_logits, legal, temp=cfg.explore_temp, generator=generator
                    )
                    act = a_lrn.clone()
                    logp_old = torch.where(is_learner, lp_lrn, torch.zeros_like(lp_lrn))
                    is_lrn_dec = is_learner & (legal.sum(dim=1) > 1)
                    if buf_logp_mag is not None:
                        if rollout_magnet is not None:
                            with ac_ctx:
                                mag_logits = rollout_magnet(v4_in)
                            mag_lp_all = F.log_softmax(
                                (mag_logits.float() * inv_explore_t).masked_fill(~legal, -1e9), dim=1
                            )
                            logp_mag = torch.where(
                                is_lrn_dec,
                                mag_lp_all.gather(1, a_lrn.unsqueeze(1)).squeeze(1),
                                torch.zeros_like(lp_lrn),
                            )
                        else:
                            logp_mag = torch.where(
                                is_lrn_dec,
                                anc_logp.gather(1, a_lrn.unsqueeze(1)).squeeze(1),
                                torch.zeros_like(lp_lrn),
                            )
                    else:
                        logp_mag = None
                ev_s4 = _rec("learner_fwd", ev_s3)

                # 2. Cohort 2: Frozen historical league checkpoints (static zero-copy view `league_sl`)
                if n_league > 0:
                    if league_shadow is not None:
                        with ac_ctx:
                            sh_logits = league_shadow(slice_v4_inputs(v4_in, league_sl))
                        a_lg, _ = _sample_gumbel_cat(sh_logits, legal[league_sl], temp=1.0, generator=generator)
                    else:
                        a_lg, _ = _sample_gumbel_cat(v10_pol_f[league_sl], legal[league_sl], temp=1.0, generator=generator)
                    act[league_sl] = torch.where(is_learner[league_sl], a_lrn[league_sl], a_lg)

                # 3. Cohort 3: Diverse Human-Clone Opponent Zoo (static zero-copy view `human_sl`)
                if n_human > 0:
                    if self.v13_human_zoo is not None:
                        a_hm = self.v13_human_zoo.select_actions(
                            step,
                            human_view,
                            dense_208[human_sl],
                            sparse_106[human_sl],
                            tactical_24[human_sl],
                            legal[human_sl],
                            actor[human_sl],
                            v10_pol_f[human_sl],
                            amp_dtype=amp_dtype,
                            sparse_dtype=sparse_dtype,
                            generator=generator,
                        )
                    elif self.human_play_run is not None:
                        sp_hp = (
                            sparse_106[human_sl]
                            if self.hp_rid == cfg.rules_id
                            else sparse_for_rules_id(sparse_106[human_sl].long(), self.hp_rid, cfg.rules_id).to(sparse_dtype)
                        )
                        with ac_ctx:
                            hp_pol = self.human_play_run(dense_208[human_sl], sp_hp, tactical_24[human_sl])
                        a_hm, _ = _sample_gumbel_cat(hp_pol, legal[human_sl], temp=human_temps, generator=generator)
                        if human_view is not None and self._use_hm_heur is not None:
                            human_view.step_idx = step
                            heur_hm_all = heuristic_play_gpu(human_view, legal[human_sl], human_meta=True, core=self.heur_core)
                            a_hm = torch.where(self._use_hm_heur, heur_hm_all, a_hm)
                    else:
                        a_hm, _ = _sample_gumbel_cat(
                            v10_pol_f[human_sl], legal[human_sl], temp=human_temps, generator=generator
                        )
                    act[human_sl] = torch.where(is_learner[human_sl], a_lrn[human_sl], a_hm)

                # 4. Cohort 4: v10 Champion (greedy) + Expert ShootMoon/StopMoon Heuristic Exploiter
                if heur_view is not None and self._use_heur_mask is not None:
                    heur_view.step_idx = step
                    a_heur_all = heuristic_play_gpu(
                        heur_view, legal[heur_sl], exploiter_mode=True, human_meta=False, core=self.heur_core
                    )
                    a_champ = v10_pol_f[heur_sl].masked_fill(~legal[heur_sl], -1e9).argmax(dim=1)
                    a_e = torch.where(self._use_heur_mask, a_heur_all, a_champ)
                    act[heur_sl] = torch.where(is_learner[heur_sl], a_lrn[heur_sl], a_e)

                ev_s5 = _rec("opp_fwd", ev_s4)

            # Store compact transition buffers
            buf_card_bin[step] = v4_in.card_bin.to(torch.uint8)
            buf_dom_bool[step] = v4_in.domain_mask
            buf_c_act[step] = v4_in.card_played_actor.to(torch.uint8)
            buf_c_trk[step] = v4_in.card_played_trick.to(torch.uint8)
            buf_c_pos[step] = v4_in.card_played_pos.to(torch.uint8)
            buf_h_card[step] = v4_in.hist_card.to(torch.uint8)
            buf_h_act[step] = v4_in.hist_actor.to(torch.uint8)
            buf_h_trk[step] = v4_in.hist_trick.to(torch.uint8)
            buf_h_pos[step] = v4_in.hist_pos.to(torch.uint8)
            buf_h_flags[step] = v4_in.hist_flags.to(torch.float16)
            buf_h_valid[step] = v4_in.hist_valid
            buf_gfeats[step] = v4_in.global_feats.to(torch.float16)
            buf_sctx[step] = v4_in.score_ctx.to(torch.float16)
            buf_legal[step] = legal
            buf_tac_bits[step] = tac_bits

            if buf_oracle_x is not None:
                if self.cohort_oracle:
                    abs_of_rel_s = (actor[:, None] + tb.arange4[None, :]) & 3
                    lrn_rel = learner_seat_mask.gather(1, abs_of_rel_s).to(oracle_x.dtype)
                    buf_oracle_x[step] = torch.cat([oracle_x, self._cohort_oh.to(oracle_x.dtype), lrn_rel], dim=1)
                else:
                    buf_oracle_x[step] = oracle_x
            buf_action[step] = act
            buf_actor[step] = actor
            buf_is_learner[step] = is_lrn_dec
            buf_logp_old[step] = logp_old
            if buf_logp_mag is not None and logp_mag is not None:
                buf_logp_mag[step] = logp_mag
            buf_anchor_logp[step] = anc_logp.half()
            buf_v10_pol[step] = v10_pol_f.half()
            buf_owner[step] = owner_lbl
            buf_dom_u8[step] = dom_u8
            buf_ctx_h[step] = octx["h"].to(torch.uint8)
            buf_ctx_th[step] = octx["table_hearts"].to(torch.uint8)
            buf_ctx_cw[step] = octx["candidate_w"]
            buf_ctx_qc[step] = octx["queen_completed"].to(torch.int8)
            buf_ctx_qb[step] = octx["queen_bundled"]
            buf_scores_rel[step] = state.match_scores.gather(1, (actor[:, None] + tb.arange4[None, :]) & 3).to(torch.int16)
            buf_trick_idx[step] = step // 4

            tracker.record_play(state, act, step)
            step_gpu(state, act, core=self.step_core)
            _rec("buf_step", ev_s5)

        ev_g0 = _mark()

        # 4. Exact terminal WTA match utility [B, 4] & GAE / Multi-Step R-NaD + TD(λ)/MC targets over plies 0..47
        u_end = self.util_table.u01_hand_outcome(
            state.match_scores, state.hand_points, target_score=hand_target, rules_id=cfg.rules_id
        )  # [B, 4]
        buf_target_score = (
            hand_target.to(device=dev, dtype=torch.int16).unsqueeze(0).expand(P, B).contiguous()
            if isinstance(hand_target, torch.Tensor)
            else torch.full((P, B), int(cfg.target_score), device=dev, dtype=torch.int16)
        )

        buf_v_base = torch.empty((P, B), device=dev, dtype=torch.float32)
        buf_v_all4: torch.Tensor | None = None
        if oracle_critic is not None and buf_oracle_x is not None:
            buf_v_all4 = torch.empty((P, B, 4), device=dev, dtype=torch.float32)
            oracle_raw = _unwrap_model(oracle_critic)
            oracle_raw.eval()
            for c0 in range(0, P, 12):
                x_ch = buf_oracle_x[c0 : c0 + 12].reshape(-1, self.oracle_in_dim)
                with ac_ctx:
                    v_ch = oracle_raw(x_ch if amp_dtype is not None else x_ch.float()).float()
                buf_v_all4[c0 : c0 + 12] = v_ch.view(-1, B, 4)
                buf_v_base[c0 : c0 + 12] = v_ch[:, 0].view(-1, B)
        else:
            buf_v_base.fill_(0.25)

        use_v13_targets = (
            use_multistep_rnad
            or (cfg.value_target_mode.lower().strip() != "mc")
            or (cfg.w_aux_hand_pts > 0.0)
            or (cfg.w_aux_moon_brier > 0.0)
        )
        if use_v13_targets:
            v13_t = compute_multistep_rnad_targets(
                u_end=u_end,
                final_hearts_abs=state.hearts_taken,
                final_queen_abs=state.queen_captor,
                final_hand_pts_abs=state.hand_points,
                buf_actor=buf_actor,
                buf_v_base=buf_v_base,
                buf_v_all4=buf_v_all4,
                buf_logp_old=buf_logp_old,
                buf_logp_mag=buf_logp_mag,
                buf_is_learner=buf_is_learner,
                is_self_game=self.seat_layout.is_self_game,
                gae_lambda=cfg.gae_lambda,
                mc_blend=cfg.value_mc_blend,
                value_target_mode=cfg.value_target_mode,
                rnad_eta=cfg.multistep_rnad_eta,
                rnad_clip=cfg.rnad_log_ratio_clip,
                zero_sum_center=True,
                match_scores_abs=state.match_scores,
                util_table=self.util_table,
                target_score=hand_target,
                rules_id=cfg.rules_id,
            )
            buf_adv = v13_t["adv"]
            buf_target_u01 = v13_t["target_u01_v13"]
            buf_target_u01_mc = v13_t["target_u01_mc"]
            buf_hearts_rel = v13_t["hearts_rel"]
            buf_queen_rel = v13_t["queen_rel"]
            buf_raw_pts_rel: torch.Tensor | None = v13_t["raw_pts_rel"].half()
            buf_eff_pts_rel: torch.Tensor | None = v13_t["eff_pts_rel"].half()
            buf_moon_cls: torch.Tensor | None = v13_t["moon_cls"].to(torch.uint8)
            buf_moon_minus26: torch.Tensor | None = v13_t.get("moon_minus26")
        else:
            # Exact per-seat GAE backward over tricks 0..11 (bootstrap trick 12 from exact terminal u_end)
            actors_12x4 = buf_actor.view(12, 4, B)
            step_vals = torch.arange(P, device=dev, dtype=torch.long).view(12, 4, 1).expand(12, 4, B)
            step_of_seat = torch.empty((12, 4, B), device=dev, dtype=torch.long)
            step_of_seat.scatter_(1, actors_12x4, step_vals)

            buf_adv = torch.zeros((P, B), device=dev, dtype=torch.float32)
            b_grid = b_idx[None, :].expand(4, B)
            gae = torch.zeros((4, B), device=dev, dtype=torch.float32)
            next_v = u_end.t().contiguous()
            lam = float(cfg.gae_lambda)
            for k in range(11, -1, -1):
                st_k = step_of_seat[k]
                v_k = buf_v_base[st_k, b_grid]
                delta = next_v - v_k
                gae = delta + lam * gae
                buf_adv[st_k, b_grid] = gae
                next_v = v_k

            # Rotate terminal outcomes to each ply's acting seat relative frame
            abs_of_rel_all = (buf_actor.unsqueeze(2) + tb.arange4.view(1, 1, 4)) & 3
            u_end_exp = u_end.unsqueeze(0).expand(P, B, 4)
            buf_target_u01 = u_end_exp.gather(2, abs_of_rel_all)
            buf_target_u01_mc = buf_target_u01
            buf_hearts_rel = state.hearts_taken.to(torch.uint8).unsqueeze(0).expand(P, B, 4).gather(2, abs_of_rel_all)
            buf_queen_rel = (state.queen_captor.clamp(0, 3).unsqueeze(0) - buf_actor) & 3
            buf_raw_pts_rel = None
            buf_eff_pts_rel = None
            buf_moon_cls = None
            buf_moon_minus26 = None

        _rec("gae_post", ev_g0)
        moon_rate_t = (state.hand_points == 26).any(dim=1).float().mean()
        zoo_mask = learner_seat_mask[n_self:] if n_self < B else learner_seat_mask
        zoo_u_all = u_end[n_self:] if n_self < B else u_end
        learner_u_zoo_t = (zoo_u_all * zoo_mask.float()).sum() / zoo_mask.float().sum().clamp_min(1.0)
        league_u_t = u_end[league_sl, 0].mean() if n_league > 0 else torch.tensor(0.25, device=dev)
        if n_human > 0:
            hm_m = learner_seat_mask[human_sl].float()
            human_u_t = (u_end[human_sl] * hm_m).sum() / hm_m.sum().clamp_min(1.0)
        else:
            human_u_t = torch.tensor(0.25, device=dev)

        if async_mode and dev.type == "cuda":
            # Defer host synchronization (.item / elapsed_time) until AsyncRolloutManager.take_ready()!
            rollout_sec = 0.0
            moon_rate = 0.0
            learner_u_zoo = 0.0
            league_u = 0.25
            human_u = 0.25
            prof_out: dict[str, float] | None = None
            pending_ev_pairs = ev_pairs if use_prof else None
        else:
            if use_prof:
                torch.cuda.synchronize(dev)
                for name, e0, e1 in ev_pairs:
                    prof_ms[name] += float(e0.elapsed_time(e1))
                prof_out = {k: round(v, 2) for k, v in prof_ms.items()}
            else:
                prof_out = None
            pending_ev_pairs = None
            moon_rate = float(moon_rate_t.item())
            learner_u_zoo = float(learner_u_zoo_t.item())
            league_u = float(league_u_t.item())
            human_u = float(human_u_t.item())
            rollout_sec = time.perf_counter() - t0

        return {
            "N": P * B,
            "B": B,
            "rollout_sec": rollout_sec,
            "hands_per_sec": B / max(1e-6, rollout_sec) if rollout_sec > 0.0 else 0.0,
            "moon_rate": moon_rate,
            "learner_u_zoo": learner_u_zoo,
            "league_u": league_u,
            "human_u": human_u,
            "moon_rate_t": moon_rate_t,
            "learner_u_zoo_t": learner_u_zoo_t,
            "league_u_t": league_u_t,
            "human_u_t": human_u_t,
            "rollout_profile_ms": prof_out,
            "_pending_ev_pairs": pending_ev_pairs,
            "card_bin": buf_card_bin.reshape(-1, 52, 7),
            "dom_bool": buf_dom_bool.reshape(-1, 52, 3),
            "c_act": buf_c_act.reshape(-1, 52),
            "c_trk": buf_c_trk.reshape(-1, 52),
            "c_pos": buf_c_pos.reshape(-1, 52),
            "h_card": buf_h_card.reshape(-1, 52),
            "h_act": buf_h_act.reshape(-1, 52),
            "h_trk": buf_h_trk.reshape(-1, 52),
            "h_pos": buf_h_pos.reshape(-1, 52),
            "h_flags": buf_h_flags.reshape(-1, 52, 4),
            "h_valid": buf_h_valid.reshape(-1, 52),
            "gfeats": buf_gfeats.reshape(-1, 66),
            "sctx": buf_sctx.reshape(-1, 16),
            "legal": buf_legal.reshape(-1, 52),
            "tac_bits": buf_tac_bits.reshape(-1, 52),
            "oracle_x": buf_oracle_x.reshape(-1, self.oracle_in_dim) if buf_oracle_x is not None else None,
            "action": buf_action.reshape(-1),
            "is_learner": buf_is_learner.reshape(-1),
            "logp_old": buf_logp_old.reshape(-1),
            "adv": buf_adv.reshape(-1),
            "anchor_logp": buf_anchor_logp.reshape(-1, 52),
            "v10_pol": buf_v10_pol.reshape(-1, 52),
            "owner": buf_owner.reshape(-1, 52),
            "dom_u8": buf_dom_u8.reshape(-1, 52),
            "ctx_h": buf_ctx_h.reshape(-1, 4),
            "ctx_th": buf_ctx_th.reshape(-1),
            "ctx_cw": buf_ctx_cw.reshape(-1, 4),
            "ctx_qc": buf_ctx_qc.reshape(-1),
            "ctx_qb": buf_ctx_qb.reshape(-1),
            "scores_rel": buf_scores_rel.reshape(-1, 4),
            "target_score": buf_target_score.reshape(-1),
            "hearts_rel": buf_hearts_rel.reshape(-1, 4),
            "queen_rel": buf_queen_rel.reshape(-1),
            "target_u01": buf_target_u01.reshape(-1, 4),
            "target_u01_mc": buf_target_u01_mc.reshape(-1, 4),
            "raw_pts_rel": buf_raw_pts_rel.reshape(-1, 4) if buf_raw_pts_rel is not None else None,
            "eff_pts_rel": buf_eff_pts_rel.reshape(-1, 4) if buf_eff_pts_rel is not None else None,
            "moon_cls": buf_moon_cls.reshape(-1) if buf_moon_cls is not None else None,
            "moon_minus26": buf_moon_minus26.reshape(-1) if buf_moon_minus26 is not None else None,
            "trick_idx": buf_trick_idx.reshape(-1),
        }


class AsyncRolloutManager:
    """Double-buffered CUDA stream overlap (`buf_A`/`buf_B` + `rollout_stream` + `cuda.Event`).

    Hides `collector.collect()` behind the learner's 24 gradient steps by executing rollouts on a
    dedicated CUDA stream against a frozen 1-rollout-lagged weight snapshot (`snap_model` /
    `snap_oracle` / optional `snap_magnet`), which is exact for PPO clipping (`logp_old`) and
    multi-step R-NaD. Falls back to identical synchronous snapshot execution on CPU.
    """

    def __init__(
        self,
        collector: OnlineZooRolloutEngine,
        model: nn.Module,
        oracle_critic: nn.Module | None,
        device: torch.device,
        *,
        seed: int,
        template_model: nn.Module | None = None,
        ema_magnet: nn.Module | None = None,
    ):
        self.collector = collector
        self.device = device
        self.use_cuda_stream = device.type == "cuda"
        self.rollout_stream = torch.cuda.Stream(device=device, priority=0) if self.use_cuda_stream else None
        self.gen_rollout = torch.Generator(device=device).manual_seed(int(seed))

        src_raw = _unwrap_model(model)
        tmpl = _unwrap_model(template_model) if template_model is not None else src_raw
        self.snap_model = copy.deepcopy(tmpl).to(device).eval()
        self.snap_model.requires_grad_(False)
        self._model_dst_params, self._model_src_params = _match_params_by_name(self.snap_model, src_raw)
        self._model_src_bufs = list(src_raw.buffers())
        self._model_dst_bufs = list(self.snap_model.buffers())

        if ema_magnet is not None and float(collector.cfg.multistep_rnad_eta) > 0.0:
            mag_raw = _unwrap_model(ema_magnet)
            self.snap_magnet: nn.Module | None = copy.deepcopy(mag_raw).to(device).eval()
            self.snap_magnet.requires_grad_(False)
            self._mag_dst_params, self._mag_src_params = _match_params_by_name(self.snap_magnet, mag_raw)
        else:
            self.snap_magnet = None
            self._mag_dst_params = []
            self._mag_src_params = []

        if oracle_critic is not None:
            orc_raw = _unwrap_model(oracle_critic)
            self.snap_oracle: nn.Module | None = copy.deepcopy(orc_raw).to(device).eval()
            self.snap_oracle.requires_grad_(False)
            self._orc_dst_params, self._orc_src_params = _match_params_by_name(self.snap_oracle, orc_raw)
        else:
            self.snap_oracle = None
            self._orc_src_params = []
            self._orc_dst_params = []

        self._ev_snap_copied = torch.cuda.Event() if self.use_cuda_stream else None
        self._ev_consume_done: torch.cuda.Event | None = None
        self._pending: tuple[dict[str, Any], torch.cuda.Event | None, torch.cuda.Event | None] | None = None

    @property
    def has_pending(self) -> bool:
        return self._pending is not None

    @torch.no_grad()
    def sync_snapshots(self) -> None:
        """Fast in-place `_foreach_copy_` of latest learner, magnet, & oracle weights onto frozen snapshots."""
        _foreach_copy_safe(self._model_dst_params, self._model_src_params)
        for dst_b, src_b in zip(self._model_dst_bufs, self._model_src_bufs):
            if dst_b.shape == src_b.shape and dst_b.dtype == src_b.dtype:
                dst_b.copy_(src_b)
        _foreach_copy_safe(self._mag_dst_params, self._mag_src_params)
        _foreach_copy_safe(self._orc_dst_params, self._orc_src_params)
        if self._ev_snap_copied is not None:
            self._ev_snap_copied.record(torch.cuda.current_stream(self.device))

    def mark_consumed(self) -> None:
        """Record that the learner stream has finished reading the active rollout buffer."""
        if self.use_cuda_stream:
            ev = torch.cuda.Event()
            ev.record(torch.cuda.current_stream(self.device))
            self._ev_consume_done = ev

    @torch.no_grad()
    def launch_next(
        self,
        league_shadow: nn.Module | None,
        *,
        amp_dtype: torch.dtype | None,
        profile: bool = False,
    ) -> None:
        assert self._pending is None, "AsyncRolloutManager.launch_next called while a rollout is already pending"
        self.sync_snapshots()
        if self.use_cuda_stream and self.rollout_stream is not None:
            assert self._ev_snap_copied is not None
            self.rollout_stream.wait_event(self._ev_snap_copied)
            if self._ev_consume_done is not None:
                self.rollout_stream.wait_event(self._ev_consume_done)
            ev_start = torch.cuda.Event(enable_timing=True)
            ev_end = torch.cuda.Event(enable_timing=True)
            with torch.cuda.stream(self.rollout_stream):
                ev_start.record(self.rollout_stream)
                buf = self.collector.collect(
                    self.snap_model,
                    self.snap_oracle,
                    league_shadow,
                    amp_dtype=amp_dtype,
                    generator=self.gen_rollout,
                    profile=profile,
                    async_mode=True,
                    ema_magnet=self.snap_magnet,
                )
                ev_end.record(self.rollout_stream)
            self._pending = (buf, ev_start, ev_end)
        else:
            buf = self.collector.collect(
                self.snap_model,
                self.snap_oracle,
                league_shadow,
                amp_dtype=amp_dtype,
                generator=self.gen_rollout,
                profile=profile,
                async_mode=False,
                ema_magnet=self.snap_magnet,
            )
            self._pending = (buf, None, None)

    @torch.no_grad()
    def take_ready(self) -> tuple[dict[str, Any], float]:
        """Wait for the pending rollout buffer, register stream handoff, and return `(buf, wait_ms)`."""
        assert self._pending is not None, "AsyncRolloutManager.take_ready called with no pending rollout"
        buf, ev_start, ev_end = self._pending
        self._pending = None
        t_w0 = time.perf_counter()
        if self.use_cuda_stream and ev_start is not None and ev_end is not None:
            cur_stream = torch.cuda.current_stream(self.device)
            cur_stream.wait_event(ev_end)
            ev_end.synchronize()
            rollout_sec = max(1e-6, float(ev_start.elapsed_time(ev_end)) / 1000.0)
            for v in buf.values():
                if isinstance(v, torch.Tensor):
                    v.record_stream(cur_stream)
            buf["rollout_sec"] = rollout_sec
            buf["hands_per_sec"] = buf["B"] / rollout_sec
            buf["moon_rate"] = float(buf["moon_rate_t"].item())
            buf["learner_u_zoo"] = float(buf["learner_u_zoo_t"].item())
            buf["league_u"] = float(buf["league_u_t"].item())
            buf["human_u"] = float(buf["human_u_t"].item())
            ev_pairs = buf.pop("_pending_ev_pairs", None)
            if ev_pairs:
                prof_ms: dict[str, float] = {}
                for name, e0, e1 in ev_pairs:
                    prof_ms[name] = prof_ms.get(name, 0.0) + float(e0.elapsed_time(e1))
                buf["rollout_profile_ms"] = {k: round(v, 2) for k, v in prof_ms.items()}
        wait_ms = (time.perf_counter() - t_w0) * 1000.0
        return buf, wait_ms


def gather_rollout_minibatch(
    buf: dict[str, Any],
    idx: torch.Tensor,
    tb: _EnvTables,
) -> dict[str, Any]:
    tac24 = unpack_tactical_bits_gpu(buf["tac_bits"][idx], tb=tb, out_dtype=torch.float32)
    inp = V4TeacherInputs(
        card_bin=buf["card_bin"][idx].float(),
        domain_mask=buf["dom_bool"][idx],
        card_played_actor=buf["c_act"][idx].long(),
        card_played_trick=buf["c_trk"][idx].long(),
        card_played_pos=buf["c_pos"][idx].long(),
        hist_card=buf["h_card"][idx].long(),
        hist_actor=buf["h_act"][idx].long(),
        hist_trick=buf["h_trk"][idx].long(),
        hist_pos=buf["h_pos"][idx].long(),
        hist_flags=buf["h_flags"][idx].float(),
        hist_valid=buf["h_valid"][idx],
        global_feats=buf["gfeats"][idx].float(),
        score_ctx=buf["sctx"][idx].float(),
        legal_mask=buf["legal"][idx],
        tactical_24=tac24,
        base_u=None,
    )
    return {
        "inp": inp,
        "oracle_x": buf["oracle_x"][idx] if buf["oracle_x"] is not None else None,
        "action": buf["action"][idx],
        "is_learner": buf["is_learner"][idx],
        "logp_old": buf["logp_old"][idx],
        "adv": buf["adv"][idx],
        "anchor_logp": buf["anchor_logp"][idx].float(),
        "v10_pol": buf["v10_pol"][idx].float(),
        "owner": buf["owner"][idx],
        "dom_mask": buf["dom_u8"][idx],
        "ctx_h": buf["ctx_h"][idx],
        "ctx_th": buf["ctx_th"][idx],
        "ctx_cw": buf["ctx_cw"][idx],
        "ctx_qc": buf["ctx_qc"][idx],
        "ctx_qb": buf["ctx_qb"][idx],
        "scores_rel": buf["scores_rel"][idx] if "scores_rel" in buf else None,
        "target_score": buf["target_score"][idx] if "target_score" in buf else None,
        "hearts_rel": buf["hearts_rel"][idx],
        "queen_rel": buf["queen_rel"][idx],
        "target_u01": buf["target_u01"][idx],
        "target_u01_mc": buf["target_u01_mc"][idx] if "target_u01_mc" in buf else buf["target_u01"][idx],
        "raw_pts_rel": buf["raw_pts_rel"][idx].float() if buf.get("raw_pts_rel") is not None else None,
        "eff_pts_rel": buf["eff_pts_rel"][idx].float() if buf.get("eff_pts_rel") is not None else None,
        "moon_cls": buf["moon_cls"][idx].long() if buf.get("moon_cls") is not None else None,
        "moon_minus26": buf["moon_minus26"][idx] if buf.get("moon_minus26") is not None else None,
        "trick_idx": buf["trick_idx"][idx],
    }


# ---------------------------------------------------------------------------
# 7. Built-in Live Evaluation (Held-out Self-Play + 114-Hand PlayOK `--split val`)
# ---------------------------------------------------------------------------


@torch.no_grad()
def build_selfplay_val_set(
    play_v10: nn.Module,
    pass_v10: nn.Module,
    human_pass: EmpiricalHumanPassModel | None,
    util_table: GPUUtilityTable,
    device: torch.device,
    *,
    n_games: int = 256,
    rules_id: int = 3,
    target_score: int = 75,
    seed: int = 99991,
    plies: tuple[int, ...] = (8, 16, 24, 32, 40),
    rank: int = 0,
    world_size: int = 1,
    v13_mode: bool = False,
) -> dict[str, Any]:
    """Fixed-seed held-out validation benchmark mixing self-play & Human-Meta passes across 5 plies.

    When `world_size > 1`, draws the exact same deals/passes globally and slices `[rank::world_size]`
    BEFORE the 52-ply rollout so every rank evaluates a disjoint `1/world_size` shard (`N×` faster,
    bit-identical global metrics after `dist.all_reduce`!).
    """
    gen = torch.Generator(device=device).manual_seed(seed)
    tb = _EnvTables.get(device)
    p_rid = int(getattr(play_v10, "ihbn_rules_id", rules_id))

    pre, pdir, mscores = deal_hands_gpu(n_games, device, rules_id=rules_id, target_score=target_score, generator=gen)
    passes = _choose_passes_with_net(
        pass_v10, pre, pdir, mscores, target_score, rules_id, explore_eps=0.0, generator=gen
    )
    half = n_games // 2
    if human_pass is not None and half < n_games:
        passes[half:, 1:] = human_pass.sample(pre[half:], pdir[half:], generator=gen)[:, 1:]

    ws = max(1, int(world_size))
    rk = max(0, int(rank))
    if ws > 1:
        sl = slice(rk, n_games, ws)
        pre = pre[sl]
        pdir = pdir[sl]
        passes = passes[sl]
        mscores = mscores[sl]

    state = apply_passes_gpu(pre, pdir, passes, mscores, rules_id=rules_id, target_score=target_score)

    snaps = []
    ply_set = set(plies)
    for ply in range(52):
        legal = legal_mask_gpu(state)
        d208, s106, tac24, _ = encode_play_obs_gpu(state, seat=None, legal_mask=legal, out_known=True, in_known=True)
        sp_p = sparse_for_rules_id(s106, p_rid, rules_id)
        pol, _ = play_v10(d208, sp_p, tac24, policy_only=True)
        if ply in ply_set:
            actor = state.current_actor
            abs_of_rel = (actor[:, None] + tb.arange4[None, :]) & 3
            my_h = state.hands[state.b_idx, actor]
            unseen = (~my_h) & (~state.played_bool)
            own = torch.where(
                unseen, (((state.card_owner_abs - actor[:, None].to(torch.int8)) & 3) - 1), -1
            ).to(torch.int8)
            c_sp = s106[:, :52]
            is_dom = (c_sp >= 208) & (c_sp < 572)
            dom_u8 = torch.where(is_dom, c_sp - tb.card_dom_base[None, :], 0).to(torch.uint8)
            v4_in, _ = extract_v4_teacher_inputs_from_state(
                state, seat=None, legal_mask=legal, tactical_24=tac24, out_known=True, in_known=True, v13_mode=v13_mode
            )
            octx = outcome_context_gpu(state, seat=None)
            snaps.append(
                {
                    "inp": v4_in,
                    "d208": d208,
                    "s106": s106,
                    "legal": legal,
                    "v10_pol": pol.float(),
                    "owner": own,
                    "dom_u8": dom_u8,
                    "abs_of_rel": abs_of_rel.clone(),
                    "scores_rel": state.match_scores.gather(1, abs_of_rel).to(torch.int16),
                    "target_score": torch.full((state.batch_size,), int(target_score), device=device, dtype=torch.int16),
                    "octx_h": octx["h"].to(torch.uint8),
                    "octx_th": octx["table_hearts"].to(torch.uint8),
                    "octx_cw": octx["candidate_w"],
                    "octx_qc": octx["queen_completed"].to(torch.int8),
                    "octx_qb": octx["queen_bundled"],
                }
            )
        act = pol.masked_fill(~legal, -1e9).argmax(dim=1)
        step_gpu(state, act)

    term_u_abs = util_table.u01_hand_outcome(state.match_scores, state.hand_points, target_score=target_score, rules_id=rules_id)
    for sn in snaps:
        sn["gt_u"] = term_u_abs.gather(1, sn["abs_of_rel"])

    return {
        "inp": concat_v4_inputs([s["inp"] for s in snaps]),
        "d208": torch.cat([s["d208"] for s in snaps], dim=0),
        "s106": torch.cat([s["s106"] for s in snaps], dim=0),
        "legal": torch.cat([s["legal"] for s in snaps], dim=0),
        "v10_pol": torch.cat([s["v10_pol"] for s in snaps], dim=0),
        "owner": torch.cat([s["owner"] for s in snaps], dim=0),
        "dom_u8": torch.cat([s["dom_u8"] for s in snaps], dim=0),
        "gt_u": torch.cat([s["gt_u"] for s in snaps], dim=0),
        "scores_rel": torch.cat([s["scores_rel"] for s in snaps], dim=0),
        "target_score": torch.cat([s["target_score"] for s in snaps], dim=0),
        "octx_h": torch.cat([s["octx_h"] for s in snaps], dim=0),
        "octx_th": torch.cat([s["octx_th"] for s in snaps], dim=0),
        "octx_cw": torch.cat([s["octx_cw"] for s in snaps], dim=0),
        "octx_qc": torch.cat([s["octx_qc"] for s in snaps], dim=0),
        "octx_qb": torch.cat([s["octx_qb"] for s in snaps], dim=0),
    }


@torch.no_grad()
def _exact_belief_sums(
    logits_156: torch.Tensor,
    owner: torch.Tensor,
    dom_u8: torch.Tensor,
) -> tuple[float, float, float, float, float]:
    """Return exact unnormalized `(joint_nll_sum, total_cards, qs_brier_sum, qs_top1_sum, qs_n)`."""
    if logits_156.shape[0] == 0:
        return 0.0, 0.0, 0.0, 0.0, 0.0
    _, info = exact_dp_belief_loss_gpu(logits_156.float(), owner, dom_u8, return_marginals=True)
    joint_nll_sum = float(info["joint_nll"].double().sum().item())
    total_cards = float(info["total_cards"])
    marg = info["marginals"]  # [M, 52, 3]
    d_l = dom_u8.long()
    allowed = torch.stack([(d_l & 1) != 0, (d_l & 2) != 0, (d_l & 4) != 0], dim=2)
    free = (owner >= 0) & (allowed.sum(dim=2) >= 2)
    qs_free = free[:, QS_INDEX]
    qn = int(qs_free.sum().item())
    if qn > 0:
        p_qs = marg[qs_free, QS_INDEX, :]
        own_qs = owner[qs_free, QS_INDEX].long().clamp(0, 2)
        y_qs = F.one_hot(own_qs, 3).float()
        qs_brier_sum = float((p_qs - y_qs).square().sum(dim=1).double().sum().item())
        qs_top1_sum = float((p_qs.argmax(dim=1) == own_qs).double().sum().item())
    else:
        qs_brier_sum = 0.0
        qs_top1_sum = 0.0
    return joint_nll_sum, total_cards, qs_brier_sum, qs_top1_sum, float(qn)


def _format_belief_metrics(
    joint_nll_sum: float,
    total_cards: float,
    qs_brier_sum: float,
    qs_top1_sum: float,
    qs_n: float,
) -> dict[str, float]:
    qn = int(round(qs_n))
    dp_nll = joint_nll_sum / max(1.0, total_cards)
    if qn > 0:
        qs_brier = qs_brier_sum / float(qn)
        qs_top1 = qs_top1_sum / float(qn)
    else:
        qs_brier = float("nan")
        qs_top1 = float("nan")
    return {
        "dp_nll": round(dp_nll, 5),
        "qs_brier": round(qs_brier, 5),
        "qs_top1": round(qs_top1, 4),
        "qs_n": qn,
    }


@torch.no_grad()
def _exact_belief_metrics(
    logits_156: torch.Tensor,
    owner: torch.Tensor,
    dom_u8: torch.Tensor,
) -> dict[str, float]:
    """Exact capacity-constrained Gibbs DP metrics matching `playok_wild_eval.py`."""
    return _format_belief_metrics(*_exact_belief_sums(logits_156, owner, dom_u8))


@torch.no_grad()
def evaluate_v12_model(
    model: nn.Module,
    self_val: dict[str, Any],
    playok_val: PlayOKV4Cache | None,
    *,
    amp_dtype: torch.dtype | None,
    chunk_size: int = 512,
    world_size: int = 1,
    has_playok_val: bool | None = None,
    total_playok_val_hands: int | None = None,
    util_table: GPUUtilityTable | None = None,
    rules_id: int = 3,
) -> dict[str, Any]:
    """Evaluate `self_val` & `playok_val` (sharded across all ranks with exact `all_reduce` when `world_size > 1`)."""
    raw = _unwrap_model(model)
    raw.eval()
    dev = self_val["owner"].device
    ac_ctx = torch.amp.autocast(device_type=dev.type, dtype=amp_dtype) if amp_dtype is not None else nullcontext()
    use_live_bu = (
        int(getattr(getattr(raw, "cfg", None), "util_res_flags", 0)) != 0
        and util_table is not None
    )
    bu_cb = _LiveBaseUCallback(util_table, rules_id=rules_id) if use_live_bu and util_table is not None else None

    def _run_batched(
        inp: V4TeacherInputs,
        *,
        scores_rel: torch.Tensor | None = None,
        octx_h: torch.Tensor | None = None,
        octx_th: torch.Tensor | None = None,
        octx_cw: torch.Tensor | None = None,
        octx_qc: torch.Tensor | None = None,
        octx_qb: torch.Tensor | None = None,
        target_score: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        M = inp.card_bin.shape[0]
        if M == 0:
            return (
                torch.empty((0, 52), device=dev, dtype=torch.float32),
                torch.empty((0, 4), device=dev, dtype=torch.float32),
                torch.empty((0, 156), device=dev, dtype=torch.float32),
            )
        can_bu = (
            bu_cb is not None
            and scores_rel is not None
            and octx_h is not None
            and octx_th is not None
            and octx_cw is not None
            and octx_qc is not None
            and octx_qb is not None
            and target_score is not None
        )
        pols, utils, bels = [], [], []
        for s0 in range(0, M, chunk_size):
            idx = torch.arange(s0, min(M, s0 + chunk_size), device=dev)
            if can_bu and bu_cb is not None:
                bu_cb.set_context(
                    scores_rel[idx],
                    octx_h[idx],
                    octx_th[idx],
                    octx_cw[idx],
                    octx_qc[idx],
                    octx_qb[idx],
                    target_score[idx],
                )
                with ac_ctx:
                    out = normalize_v4_output(raw(slice_v4_inputs(inp, idx), policy_only=False, base_u_fn=bu_cb))
            else:
                with ac_ctx:
                    out = normalize_v4_output(raw(slice_v4_inputs(inp, idx), policy_only=False))
            pols.append(out.policy_logits.float())
            utils.append(out.utility_pred.float())
            bels.append(out.belief_logits.float().reshape(-1, 156))
        return torch.cat(pols, dim=0), torch.cat(utils, dim=0), torch.cat(bels, dim=0)

    # 1. Held-out self-play / mixed-pass validation (local shard sums)
    sp_pol, sp_u, sp_bel = _run_batched(
        self_val["inp"],
        scores_rel=self_val.get("scores_rel"),
        octx_h=self_val.get("octx_h"),
        octx_th=self_val.get("octx_th"),
        octx_cw=self_val.get("octx_cw"),
        octx_qc=self_val.get("octx_qc"),
        octx_qb=self_val.get("octx_qb"),
        target_score=self_val.get("target_score"),
    )
    sp_nll, sp_cards, sp_qbr, sp_qt1, sp_qn = _exact_belief_sums(sp_bel, self_val["owner"], self_val["dom_u8"])
    sp_u_sq = float((sp_u - self_val["gt_u"]).square().double().sum().item())
    sp_u_n = float(sp_u.numel())
    nf = self_val["legal"].sum(dim=1) >= 2
    nf_n = int(nf.sum().item())
    if nf_n > 0:
        sp_pkl = float(
            DistillationLossV4.masked_kl_divergence(sp_pol[nf], self_val["v10_pol"][nf], self_val["legal"][nf])
            .double()
            .sum()
            .item()
        )
        sp_ptop1 = float(
            (
                sp_pol[nf].masked_fill(~self_val["legal"][nf], -1e9).argmax(dim=1)
                == self_val["v10_pol"][nf].masked_fill(~self_val["legal"][nf], -1e9).argmax(dim=1)
            )
            .double()
            .sum()
            .item()
        )
    else:
        sp_pkl, sp_ptop1 = 0.0, 0.0

    # 2. Strictly unseen PlayOK `--split val` (local shard sums)
    eval_pk = (playok_val is not None) if has_playok_val is None else bool(has_playok_val)
    pk_nll = pk_cards = pk_qbr = pk_qt1 = pk_qn = pk_u_sq = pk_u_n = pk_states = pk_hands = 0.0
    if playok_val is not None and playok_val.owner.shape[0] > 0:
        _, pk_u, pk_bel = _run_batched(
            playok_val.inp,
            scores_rel=playok_val.scores_rel,
            octx_h=playok_val.octx_h,
            octx_th=playok_val.octx_th,
            octx_cw=playok_val.octx_cw,
            octx_qc=playok_val.octx_qc,
            octx_qb=playok_val.octx_qb,
            target_score=playok_val.target_score,
        )
        pk_nll, pk_cards, pk_qbr, pk_qt1, pk_qn = _exact_belief_sums(pk_bel, playok_val.owner, playok_val.dom_mask)
        pk_u_sq = float((pk_u - playok_val.target_u01).square().double().sum().item())
        pk_u_n = float(pk_u.numel())
        pk_states = float(playok_val.owner.shape[0])
        pk_hands = float(playok_val.n_hands)

    # Single tiny float64 AllReduce across all ranks (152 bytes, exact global sums -> bit-identical to 1-GPU!)
    acc = torch.tensor(
        [
            sp_nll, sp_cards, sp_qbr, sp_qt1, sp_qn, sp_u_sq, sp_u_n, sp_pkl, sp_ptop1, float(nf_n),
            pk_nll, pk_cards, pk_qbr, pk_qt1, pk_qn, pk_u_sq, pk_u_n, pk_states, pk_hands,
        ],
        device=dev,
        dtype=torch.float64,
    )
    if world_size > 1 and dist.is_available() and dist.is_initialized():
        dist.all_reduce(acc, op=dist.ReduceOp.SUM)
    v = acc.tolist()

    sp_bel_m = _format_belief_metrics(v[0], v[1], v[2], v[3], v[4])
    res: dict[str, Any] = {
        "self_val": {
            **sp_bel_m,
            "util_mse": round(v[5] / max(1.0, v[6]), 6),
            "pol_kl_v10": round(v[7] / max(1.0, v[9]), 4),
            "pol_top1_v10": round(v[8] / max(1.0, v[9]), 4),
        }
    }
    if eval_pk and v[17] > 0.0:
        pk_bel_m = _format_belief_metrics(v[10], v[11], v[12], v[13], v[14])
        res["playok_val"] = {
            "n_hands": int(total_playok_val_hands) if total_playok_val_hands is not None else int(round(v[18])),
            "n_states": int(round(v[17])),
            **pk_bel_m,
            "util_mse": round(v[15] / max(1.0, v[16]), 6),
        }
    return res


@torch.no_grad()
def evaluate_v10_baselines(
    bel_v10: nn.Module,
    self_val: dict[str, Any],
    playok_val: PlayOKV4Cache | None,
    *,
    world_size: int = 1,
    has_playok_val: bool | None = None,
    total_playok_val_hands: int | None = None,
) -> dict[str, Any]:
    """Evaluate v10 belief baseline (sharded across all ranks with exact `all_reduce` when `world_size > 1`)."""
    b_rid = int(getattr(bel_v10, "ihbn_rules_id", 3))
    dev = self_val["owner"].device
    sp_s = sparse_for_rules_id(self_val["s106"].long(), b_rid, 3)
    sp_b10 = bel_v10(self_val["d208"].float(), sp_s)
    sp_nll, sp_cards, sp_qbr, sp_qt1, sp_qn = _exact_belief_sums(sp_b10, self_val["owner"], self_val["dom_u8"])

    eval_pk = (playok_val is not None) if has_playok_val is None else bool(has_playok_val)
    pk_nll = pk_cards = pk_qbr = pk_qt1 = pk_qn = pk_hands = 0.0
    if playok_val is not None and playok_val.owner.shape[0] > 0:
        pk_s = sparse_for_rules_id(playok_val.sparse_106.long(), b_rid, 3)
        pk_b10 = bel_v10(playok_val.dense_208.float(), pk_s)
        pk_nll, pk_cards, pk_qbr, pk_qt1, pk_qn = _exact_belief_sums(pk_b10, playok_val.owner, playok_val.dom_mask)
        pk_hands = float(playok_val.n_hands)

    acc = torch.tensor(
        [sp_nll, sp_cards, sp_qbr, sp_qt1, sp_qn, pk_nll, pk_cards, pk_qbr, pk_qt1, pk_qn, pk_hands],
        device=dev,
        dtype=torch.float64,
    )
    if world_size > 1 and dist.is_available() and dist.is_initialized():
        dist.all_reduce(acc, op=dist.ReduceOp.SUM)
    v = acc.tolist()

    out: dict[str, Any] = {"self_val_v10": _format_belief_metrics(v[0], v[1], v[2], v[3], v[4])}
    if eval_pk and v[6] > 0.0:
        out["playok_val_v10"] = {
            "n_hands": int(total_playok_val_hands) if total_playok_val_hands is not None else int(round(v[10])),
            **_format_belief_metrics(v[5], v[6], v[7], v[8], v[9]),
        }
    return out


# ---------------------------------------------------------------------------
# 8. Main v12 Online Training Loop
# ---------------------------------------------------------------------------


def _cosine_lr(step: int, total_steps: int, warmup_steps: int, lr_max: float, lr_min: float) -> float:
    if step <= warmup_steps and warmup_steps > 0:
        return lr_max * (step / float(warmup_steps))
    prog = min(1.0, max(0.0, (step - warmup_steps) / float(max(1, total_steps - warmup_steps))))
    return lr_min + 0.5 * (lr_max - lr_min) * (1.0 + math.cos(math.pi * prog))


def _detect_gpu_peak_flops_for_name(gpu_name: str, *, fp8: bool = False) -> float:
    """Return single-GPU dense BF16 or FP8 peak FLOP/s from a CUDA device name string."""
    name = gpu_name.upper()
    if "B200" in name or "GB200" in name:
        return 4500e12 if fp8 else 2250e12
    if "B100" in name:
        return 3600e12 if fp8 else 1800e12
    if "H200" in name or "H100" in name:
        return 1979e12 if fp8 else 989e12
    if "A100" in name:
        return 312e12  # A100 has no native FP8 Tensor Cores
    if "L40" in name:
        return 362e12 if fp8 else 181e12
    if "4090" in name:
        return 330e12 if fp8 else 165e12
    return 1979e12 if fp8 else 989e12


def _detect_gpu_peak_flops(device: torch.device, *, fp8: bool = False) -> float:
    """Return single-GPU dense BF16 or FP8 peak FLOP/s for MFU reporting (auto-detects H100/H200/B200/A100)."""
    if device.type != "cuda":
        return 1e12
    return _detect_gpu_peak_flops_for_name(torch.cuda.get_device_name(device), fp8=fp8)


def _detect_gpu_peak_bf16_flops(device: torch.device) -> float:
    """Backward-compatible wrapper returning single-GPU dense BF16 peak FLOP/s."""
    return _detect_gpu_peak_flops(device, fp8=False)


def run_v12_online_training(
    cfg: V12Config,
    *,
    commit_fn: Callable[[], None] | None = None,
) -> dict[str, Any]:
    rank, world_size, local_rank, device = setup_distributed()
    is_main = rank == 0

    sdpa_info: dict[str, Any] = {}
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        sdpa_info = configure_sdpa_for_device(
            device,
            arch=cfg.arch,
            minibatch_size=cfg.minibatch_size,
            batch_games=cfg.batch_games,
            is_main=is_main,
        )
        _ = torch.empty(1, device=device)
        torch.cuda.reset_peak_memory_stats(device)

    # Seed identically across all ranks for model, oracle_critic, aux_heads, and ema_magnet initialization
    # (prevents divergent random R-NaD targets across DDP ranks; per-rank rollout RNG diverges below!).
    base_seed = int(cfg.seed)
    torch.manual_seed(base_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(base_seed)
    np.random.seed(base_seed)

    per_gpu_peak_bf16 = _detect_gpu_peak_flops(device, fp8=False)
    per_gpu_peak_fp8 = _detect_gpu_peak_flops(device, fp8=True)
    eff_lr, eff_lr_min, eff_warmup, lr_mult = compute_scaled_lr_schedule(
        cfg.lr,
        cfg.lr_min,
        cfg.warmup_steps,
        cfg.minibatch_size,
        world_size,
        auto_scale=cfg.auto_scale_lr,
    )
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and cfg.bf16) else None
    ac_ctx = torch.amp.autocast(device_type=device.type, dtype=amp_dtype) if amp_dtype is not None else nullcontext()

    out_dir = Path(cfg.out_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Load static utility table & frozen v10 / Human-Meta models
    util_table = GPUUtilityTable(cfg.core_dir).to(device)
    mdir = Path(cfg.models_dir)
    play_v10 = frozen_ihbn((mdir / "play.ihbn").read_bytes(), device)
    pass_path = (
        Path(cfg.self_play_pass_ckpt)
        if (cfg.self_play_pass_ckpt and Path(cfg.self_play_pass_ckpt).is_file())
        else (mdir / "pass.ihbn")
    )
    pass_v10 = load_frozen_pass_ihbn(pass_path.read_bytes(), device)
    bel_v10 = frozen_ihbn((mdir / "belief.ihbn").read_bytes(), device)

    human_play = None
    if cfg.human_play_path and Path(cfg.human_play_path).is_file():
        human_play = frozen_ihbn(Path(cfg.human_play_path).read_bytes(), device)

    # 2. Load strictly disjoint PlayOK `--split train` & `--split val` (rank-sharded when world_size > 1)
    playok_train, playok_val, human_pass, playok_info = load_strict_playok_splits(
        cfg, util_table, device, rank=rank, world_size=world_size
    )
    has_playok_val = int(playok_info.get("n_val_hands", 0)) > 0
    total_playok_val_hands = int(playok_info.get("n_val_hands", 0))

    # 3. Build pluggable v12/v13 model (+ optional training-only OracleCriticGPU & AuxHandValueHeads)
    arch_kw = dict(cfg.arch_kwargs)
    arch_kw.setdefault("dropout", float(cfg.dropout))
    if cfg.v13_mode:
        arch_kw.setdefault("util_res_flags", 1)
        if cfg.arch.lower().strip().startswith("v4c"):
            arch_kw.setdefault("grid_feat_dim", 20)
    model, arch_meta = build_v12_model(cfg.arch, **arch_kw)
    model = model.to(device)
    oracle_in_dim = ORACLE_DIM + ORACLE_COHORT_DIM if cfg.cohort_oracle else ORACLE_DIM
    oracle_critic = OracleCriticGPU(in_dim=oracle_in_dim).to(device) if cfg.use_oracle_critic else None
    aux_heads: AuxHandValueHeads | None = (
        AuxHandValueHeads(hidden_dim=cfg.aux_hidden_dim).to(device)
        if (float(cfg.w_aux_hand_pts) > 0.0 or float(cfg.w_aux_moon_brier) > 0.0)
        else None
    )
    raw_value_loss_fn = ValueLossGPU().to(device)
    value_loss_fn: nn.Module = raw_value_loss_fn
    live_base_u_cb: _LiveBaseUCallback | None = (
        _LiveBaseUCallback(util_table, rules_id=cfg.rules_id)
        if int(getattr(getattr(model, "cfg", None), "util_res_flags", 0)) != 0
        else None
    )
    tb = _EnvTables.get(device)

    # 4. Resume model/oracle/aux weights BEFORE optional FP8 conversion, optimizer construction, & DDP wrap
    start_step = 0
    best_score = float("inf")
    ckpt_to_load: Path | None = None
    if cfg.resume == "auto" and (out_dir / "latest_v12.pt").is_file():
        ckpt_to_load = out_dir / "latest_v12.pt"
    elif cfg.resume not in ("auto", "never", "") and Path(cfg.resume).is_file():
        ckpt_to_load = Path(cfg.resume)

    ck: dict[str, Any] | None = None
    if ckpt_to_load is not None:
        ck = torch.load(ckpt_to_load, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        if oracle_critic is not None and "oracle" in ck and ck["oracle"] is not None:
            try:
                oracle_critic.load_state_dict(ck["oracle"])
            except RuntimeError as exc:
                if is_main:
                    print(f"[v12] warning: skipping oracle_critic resume due to shape change ({exc})", flush=True)
        if aux_heads is not None and ck.get("aux_heads") is not None:
            aux_heads.load_state_dict(ck["aux_heads"], strict=False)
        start_step = int(ck.get("step", 0))
        best_score = float(ck.get("best_score", float("inf")))
        if is_main:
            print(f"[v12] Resumed from {ckpt_to_load} at step={start_step} best_score={best_score:.5f}", flush=True)
    def _load_warm_start_into_model(
        target_model: nn.Module, ckpt_path: str, *, log_prefix: str = "warm_start"
    ) -> dict[str, Any]:
        ws_ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        ws_sd = {k.removeprefix("_orig_mod."): v for k, v in ws_ck["model"].items()}
        cur_sd = target_model.state_dict()
        # Handle V4C grid_in_proj 19 -> 20 channel expansion (zero-init ch19 is_2c_active for exact v12 identity)
        gkey = "grid_in_proj.weight"
        if gkey in ws_sd and gkey in cur_sd and ws_sd[gkey].shape != cur_sd[gkey].shape:
            old_w = ws_sd[gkey]
            new_w = cur_sd[gkey]
            if old_w.ndim == 2 and new_w.ndim == 2 and old_w.shape[0] == new_w.shape[0] and old_w.shape[1] < new_w.shape[1]:
                padded = torch.zeros_like(new_w)
                padded[:, : old_w.shape[1]] = old_w.to(dtype=new_w.dtype, device=new_w.device)
                ws_sd[gkey] = padded
                if is_main:
                    print(f"[v12] {log_prefix}: zero-padded {gkey} {tuple(old_w.shape)} -> {tuple(new_w.shape)}", flush=True)
        # When upgrading legacy util_res_flags=0 -> v13 util_res_flags=1, zero-init final utility_res_net layer
        # so the clamped 2*tanh residual starts at exact base_u identity rather than v12 standalone logits.
        ws_cfg = ws_ck.get("arch_meta", {}).get("config", {})
        ws_ur_flags = int(ws_cfg.get("util_res_flags", 0)) if isinstance(ws_cfg, dict) else 0
        cur_ur_flags = int(getattr(getattr(target_model, "cfg", None), "util_res_flags", 0))
        if ws_ur_flags == 0 and cur_ur_flags != 0:
            for ukey in ("utility_res_net.3.weight", "utility_res_net.3.bias"):
                if ukey in ws_sd:
                    ws_sd[ukey] = torch.zeros_like(ws_sd[ukey])
            if is_main:
                print(
                    f"[v12] {log_prefix}: zero-initialized utility_res_net.3 for v12(0)->v13(1) base_u residual upgrade",
                    flush=True,
                )
        target_model.load_state_dict(ws_sd, strict=True)
        return ws_ck

    if ck is None and cfg.warm_start_ckpt and Path(cfg.warm_start_ckpt).is_file():
        ws_ck = _load_warm_start_into_model(model, cfg.warm_start_ckpt, log_prefix="warm_start")
        if is_main:
            print(
                f"[v12] Warm-started model weights from {cfg.warm_start_ckpt} "
                f"(src_step={ws_ck.get('step', '?')}, reset start_step=0)",
                flush=True,
            )

    # Frozen warm-start policy-logit KL anchor (v14 --search-calibrated): keeps PIMC root policy prior
    # anchored to the shipped v12 teacher while belief & value/utility heads train freely!
    ws_policy_anchor: nn.Module | None = None
    if float(cfg.w_anchor_policy_kl) > 0.0:
        if ck is not None and cfg.warm_start_ckpt and Path(cfg.warm_start_ckpt).is_file():
            ws_policy_anchor, _ = build_v12_model(cfg.arch, **arch_kw)
            ws_policy_anchor = ws_policy_anchor.to(device)
            _load_warm_start_into_model(ws_policy_anchor, cfg.warm_start_ckpt, log_prefix="ws_anchor")
        else:
            ws_policy_anchor = copy.deepcopy(model).to(device)
        ws_policy_anchor.eval()
        for p in ws_policy_anchor.parameters():
            p.requires_grad_(False)
        if is_main:
            src_lbl = cfg.warm_start_ckpt if (cfg.warm_start_ckpt and Path(cfg.warm_start_ckpt).is_file()) else "init_model"
            print(
                f"[v14] Frozen policy-logit KL anchor active: w_anchor_policy_kl={cfg.w_anchor_policy_kl:.3f} "
                f"temp={cfg.anchor_policy_temp:.2f} src={src_lbl}",
                flush=True,
            )

    # Keep clean BF16/FP32 template for EMA Magnet, LeaguePool shadow, & AsyncRolloutManager BEFORE FP8 conversion
    ema_magnet: nn.Module | None = None
    if (cfg.w_rnad_kl > 0.0 or cfg.multistep_rnad_eta > 0.0) and 0.0 < cfg.ema_magnet_decay < 1.0:
        ema_magnet = copy.deepcopy(model).to(device)
        if ck is not None and ck.get("ema_magnet") is not None:
            ema_magnet.load_state_dict(ck["ema_magnet"])
        ema_magnet.eval()
        for p in ema_magnet.parameters():
            p.requires_grad_(False)

    clean_eval_template: nn.Module | None = None
    if cfg.fp8_linear:
        clean_eval_template = ema_magnet if ema_magnet is not None else copy.deepcopy(model).to("cpu").eval()

    fp8_active = False
    fp8_info: dict[str, Any] = {"active": False, "reason": "disabled"}
    if cfg.fp8_linear:
        fp8_active, fp8_info = apply_fp8_linear_training(
            model, recipe=cfg.fp8_recipe, device=device, is_main=is_main
        )

    # Construct optimizers AFTER optional FP8 linear conversion so AdamW tracks live Parameter objects!
    opt_kw: dict[str, Any] = {"lr": eff_lr, "weight_decay": cfg.weight_decay}
    if device.type == "cuda":
        opt_kw["fused"] = True
    opt_params = list(model.parameters()) + (list(aux_heads.parameters()) if aux_heads is not None else [])
    opt = torch.optim.AdamW(opt_params, **opt_kw)
    opt_oracle = (
        torch.optim.AdamW(oracle_critic.parameters(), lr=cfg.lr_oracle, weight_decay=1e-4, fused=(device.type == "cuda"))
        if oracle_critic is not None
        else None
    )
    if ck is not None:
        if "opt" in ck and ck["opt"] is not None:
            try:
                opt.load_state_dict(ck["opt"])
            except Exception as exc:
                if is_main:
                    print(f"[v12] warning: could not restore optimizer state ({exc}); continuing fresh opt", flush=True)
        if opt_oracle is not None and "opt_oracle" in ck and ck["opt_oracle"] is not None:
            try:
                opt_oracle.load_state_dict(ck["opt_oracle"])
            except Exception as exc:
                if is_main:
                    print(f"[v12] warning: could not restore oracle optimizer state ({exc}); continuing fresh opt_oracle", flush=True)

    # Wrap model, oracle_critic, & aux_heads in DDP (broadcasts rank-0 weights & buffers to all ranks),
    # with overlapped bucket sizing + BF16 gradient compression hook!
    train_model: nn.Module = model
    train_oracle: nn.Module | None = oracle_critic
    train_aux_heads: nn.Module | None = aux_heads
    if world_size > 1:
        bucket_mb = 4 if int(arch_meta.get("params", 0)) <= 12_000_000 else 12
        ddp_model = nn.parallel.DistributedDataParallel(
            model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            find_unused_parameters=False,
            bucket_cap_mb=bucket_mb,
            gradient_as_bucket_view=True,
        )
        if device.type == "cuda" and cfg.bf16:
            try:
                from torch.distributed.algorithms.ddp_comm_hooks import default_hooks as ddp_hooks

                ddp_model.register_comm_hook(state=None, hook=ddp_hooks.bf16_compress_hook)
                if is_main:
                    print(
                        f"[v12] DDP enabled: bucket_cap_mb={bucket_mb}, gradient_as_bucket_view=True, "
                        f"bf16_compress_hook=ON",
                        flush=True,
                    )
            except Exception as exc:
                if is_main:
                    print(f"[v12] bf16_compress_hook skipped: {exc}", flush=True)
        train_model = ddp_model
        if oracle_critic is not None:
            train_oracle = nn.parallel.DistributedDataParallel(
                oracle_critic,
                device_ids=[local_rank] if device.type == "cuda" else None,
                find_unused_parameters=False,
                gradient_as_bucket_view=True,
            )
        if aux_heads is not None:
            train_aux_heads = nn.parallel.DistributedDataParallel(
                aux_heads,
                device_ids=[local_rank] if device.type == "cuda" else None,
                find_unused_parameters=False,
                gradient_as_bucket_view=True,
            )

    # Broadcast EMA Magnet & Frozen Warm-Start Policy Anchor from rank 0 so all ranks share bit-identical targets!
    if ema_magnet is not None and world_size > 1:
        with torch.no_grad():
            for p in ema_magnet.parameters():
                dist.broadcast(p.data, src=0)
            for b in ema_magnet.buffers():
                dist.broadcast(b.data, src=0)
    if ws_policy_anchor is not None and world_size > 1:
        with torch.no_grad():
            for p in ws_policy_anchor.parameters():
                dist.broadcast(p.data, src=0)
            for b in ws_policy_anchor.buffers():
                dist.broadcast(b.data, src=0)

    # Now diverge per-rank RNG for independent multi-GPU rollout & minibatch sampling!
    rank_seed = base_seed + rank * 1009
    torch.manual_seed(rank_seed)
    if device.type == "cuda":
        torch.cuda.manual_seed(rank_seed)
    np.random.seed(rank_seed)
    gen = torch.Generator(device=device).manual_seed(rank_seed)
    np_rng = np.random.default_rng(rank_seed)

    ema_magnet_run: nn.Module | None = _PolicyOnlyWrapper(ema_magnet) if ema_magnet is not None else None
    ws_anchor_run: nn.Module | None = _PolicyOnlyWrapper(ws_policy_anchor) if ws_policy_anchor is not None else None
    swap_cd_core: Callable | None = _swap_cd_core
    sinkhorn_fn = _FastImplicitSinkhornLoss(
        device, compile_fn=cfg.compile_train, qs_weight=3.0, brier_weight=1.0
    )

    if cfg.compile_train and device.type == "cuda":
        if world_size > 1:
            try:
                torch._dynamo.config.optimize_ddp = True
            except Exception:
                pass
        try:
            train_model = torch.compile(train_model, dynamic=False)
        except Exception as exc:
            if is_main:
                print(f"[v12] torch.compile(train_model) fallback to eager: {exc}", flush=True)
        if ema_magnet_run is not None:
            try:
                ema_magnet_run = torch.compile(ema_magnet_run, dynamic=False)
            except Exception as exc:
                if is_main:
                    print(f"[v12] torch.compile(ema_magnet) fallback to eager: {exc}", flush=True)
        if ws_anchor_run is not None:
            try:
                ws_anchor_run = torch.compile(ws_anchor_run, dynamic=False)
            except Exception as exc:
                if is_main:
                    print(f"[v12] torch.compile(ws_anchor) fallback to eager: {exc}", flush=True)
        try:
            value_loss_fn = torch.compile(value_loss_fn, dynamic=False)
        except Exception as exc:
            if is_main:
                print(f"[v12] torch.compile(value_loss_fn) fallback to eager: {exc}", flush=True)
        try:
            swap_cd_core = torch.compile(_swap_cd_core, dynamic=False)
        except Exception as exc:
            swap_cd_core = _swap_cd_core
            if is_main:
                print(f"[v12] torch.compile(swap_cd_core) fallback to eager: {exc}", flush=True)

    # Pre-cache name-matched parameter lists for zero-overhead FP8-safe _foreach_lerp_ EMA update
    if ema_magnet is not None:
        ema_dst_params, ema_src_params = _match_params_by_name(ema_magnet, model)
    else:
        ema_dst_params, ema_src_params = [], []

    # Pre-allocate static blend padding tensors (zero per-step allocations!)
    n_real = (
        int(round(cfg.minibatch_size * cfg.real_playok_frac))
        if (playok_train is not None and cfg.real_playok_frac > 0.0)
        else 0
    )
    n_synth = cfg.minibatch_size - n_real
    _zeros_real_bool = torch.zeros((n_real,), device=device, dtype=torch.bool) if n_real > 0 else None
    _zeros_real_f32 = torch.zeros((n_real,), device=device, dtype=torch.float32) if n_real > 0 else None
    _zeros_real_52 = torch.zeros((n_real, 52), device=device, dtype=torch.float32) if n_real > 0 else None
    _is_synth_static = (
        torch.cat(
            [
                torch.ones((n_synth,), device=device, dtype=torch.bool),
                torch.zeros((n_real,), device=device, dtype=torch.bool),
            ],
            dim=0,
        )
        if n_real > 0
        else torch.ones((n_synth,), device=device, dtype=torch.bool)
    )

    # 5. Build sharded held-out self-play validation set & evaluate v10 baselines across all ranks (N× faster!)
    self_val = build_selfplay_val_set(
        play_v10,
        pass_v10,
        human_pass,
        util_table,
        device,
        n_games=cfg.self_val_games,
        rules_id=cfg.rules_id,
        target_score=cfg.target_score,
        seed=cfg.seed + 7777,
        rank=rank,
        world_size=world_size,
        v13_mode=cfg.v13_mode,
    )
    v10_base = evaluate_v10_baselines(
        bel_v10,
        self_val,
        playok_val,
        world_size=world_size,
        has_playok_val=has_playok_val,
        total_playok_val_hands=total_playok_val_hands,
    )

    # 6. Online Zoo Collector, PFSP Historical League Pool (with resume persistence!), & optional AsyncRolloutManager
    collector = OnlineZooRolloutEngine(cfg, util_table, play_v10, pass_v10, human_play, human_pass, device)
    league = LeaguePool(max_size=cfg.league_pool_size, store_bf16=cfg.bf16, pfsp_beta=cfg.pfsp_beta)
    if ck is not None and ck.get("league"):
        n_lg_restored = league.load_state_dict(ck["league"])
        if ck.get("league_pfsp") is not None:
            league.pfsp.load_state_dict(ck["league_pfsp"])
        if is_main and n_lg_restored > 0:
            print(f"[v12] Restored {n_lg_restored} historical league snapshots from checkpoint", flush=True)

    if is_main:
        gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else str(device)
        peak_s = (
            f"peak_bf16={per_gpu_peak_bf16 / 1e12:.0f} TF / peak_fp8={per_gpu_peak_fp8 / 1e12:.0f} TF"
            if fp8_active
            else f"peak_bf16={per_gpu_peak_bf16 / 1e12:.0f} TF/GPU"
        )
        print(
            f"[v12] GPU={gpu_name} ({peak_s}) "
            f"world_size={world_size} arch={arch_meta['arch']} "
            f"({arch_meta['class']}, {arch_meta['params']:,} params, {arch_meta['train_mflops']:.1f} MFLOPs/pos) "
            f"bf16={cfg.bf16} fp8={fp8_active} compile={cfg.compile_train} async_rollout={cfg.async_rollout} "
            f"dropout={arch_kw.get('dropout', 0.0):.3f} bel_l2={cfg.belief_logit_l2:.1e}",
            flush=True,
        )
        if cfg.auto_scale_lr:
            print(
                f"[v12] Auto-scaled LR for global_MB={cfg.minibatch_size * world_size:,}: "
                f"lr={cfg.lr:.2e}->{eff_lr:.2e} (x{lr_mult:.2f}), warmup={cfg.warmup_steps}->{eff_warmup}",
                flush=True,
            )
        print(f"[v12] PlayOK split: {json.dumps(playok_info)}", flush=True)
        fs, fl, fh, fe = collector.effective_fracs
        sl_info = collector.seat_layout
        zoo_tag = (
            f"v13_human_zoo(clones={collector.v13_human_zoo.num_play_clones}, "
            f"neural_pass={'YES' if collector.v13_human_zoo.has_neural_pass else 'NO'}, "
            f"1v3={sl_info.n_human_1v3}, 2v2={sl_info.n_human_2v2})"
            if collector.v13_human_zoo is not None
            else f"legacy(human_play={'YES' if human_play else 'v10+temp'})"
        )
        print(
            f"[v12] Zoo: self={fs:.2f} league={fl:.2f}(pfsp={cfg.pfsp_beta:.1f}) "
            f"human={fh:.2f}[{zoo_tag}, emp_pass={'YES' if human_pass else 'synth'}] "
            f"heur={fe:.2f} | self_pass={pass_path.name} real_frac={cfg.real_playok_frac:.3f} "
            f"E[lrn]={sl_info.expected_learner_frac:.3f}",
            flush=True,
        )
        if (
            cfg.v13_mode
            or cfg.mixed_targets
            or cfg.pass_mask_frac > 0.0
            or cfg.cohort_oracle
            or cfg.multistep_rnad_eta > 0.0
            or cfg.value_target_mode != "mc"
            or cfg.trick_stratified_adv
            or cfg.w_aux_hand_pts > 0.0
            or cfg.w_aux_moon_brier > 0.0
        ):
            print(
                f"[v13] Engine: v13_mode={cfg.v13_mode} mixed_tgt={cfg.mixed_targets} "
                f"pass_mask={cfg.pass_mask_frac:.2f} cohort_oracle={cfg.cohort_oracle} "
                f"rnad_eta={cfg.multistep_rnad_eta:.3f} w_rnad_kl={cfg.w_rnad_kl:.3f} "
                f"distill={cfg.w_distill_start:.2f}->{cfg.w_distill_end:.2f} "
                f"val_mode={cfg.value_target_mode}(mc={cfg.value_mc_blend:.2f}) "
                f"trick_adv={cfg.trick_stratified_adv} "
                f"w_aux_pts={cfg.w_aux_hand_pts:.2f} w_aux_moon_br={cfg.w_aux_moon_brier:.2f}",
                flush=True,
            )
        print(f"[v12] v10 baselines: {json.dumps(v10_base)}", flush=True)

    shadow_template = clean_eval_template if clean_eval_template is not None else model
    async_mgr: AsyncRolloutManager | None = (
        AsyncRolloutManager(
            collector,
            model,
            oracle_critic,
            device,
            seed=rank_seed + 500003,
            template_model=clean_eval_template,
            ema_magnet=ema_magnet,
        )
        if cfg.async_rollout
        else None
    )
    ckpt_saver = _AsyncCheckpointSaver(enabled=(world_size > 1))

    eval_history: list[dict[str, Any]] = []
    ev0 = evaluate_v12_model(
        model,
        self_val,
        playok_val,
        amp_dtype=amp_dtype,
        world_size=world_size,
        has_playok_val=has_playok_val,
        total_playok_val_hands=total_playok_val_hands,
        util_table=util_table,
        rules_id=cfg.rules_id,
    )
    if is_main:
        ev0["step"] = start_step
        eval_history.append(ev0)
        print(f"[v12 eval step={start_step:5d}] {json.dumps(ev0)}", flush=True)

    # 7. Training loop (with separate cold-compile vs steady-state throughput & sub-stage profiling)
    t_wall0 = time.perf_counter()
    tot_rollout_sec = 0.0
    tot_train_sec = 0.0
    tot_dp_sec = 0.0
    tot_hands = 0
    tot_train_pos = 0
    ss_rollout_sec = 0.0
    ss_hands = 0
    ss_train_sec = 0.0
    ss_train_pos = 0
    ss_rollout_wait_ms = 0.0
    ss_rollout_wait_n = 0
    n_rollouts = 0
    nan_count = 0
    last_zoo_u = 0.25
    last_human_u = 0.25
    last_league_u = 0.25

    step = start_step
    rollout_buf: dict[str, Any] | None = None
    rollout_perm: torch.Tensor | None = None
    rollout_cursor = 0
    rollout_steps_used = 0

    # Steady-state CUDA event profiler (rollout #2 & steps 10..25 -> zero overhead outside window!)
    prof_rollout_ms: dict[str, float] | None = None
    prof_train_keys = (
        "gather_aug", "model_fwd", "sinkhorn_qs", "exact_dp",
        "val_util", "ema_magnet", "ppo_distill", "bwd_opt_ema", "oracle_step",
    )
    prof_train_acc = {k: 0.0 for k in prof_train_keys}
    prof_train_events: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []
    prof_train_steps = 0
    prof_train_summary: dict[str, float] | None = None
    prof_win_start = start_step + 10
    prof_win_end = start_step + 25

    metric_keys = (
        "loss", "bel_sk", "bel_dp", "qs_aux", "moon_aux",
        "aux_pts", "aux_moon_br",
        "ppo", "rnad_kl", "distill", "anchor_pol", "val_nll", "util_mse", "ent",
    )
    metrics_gpu: dict[str, torch.Tensor] = {k: torch.zeros((), device=device, dtype=torch.float32) for k in metric_keys}
    nan_gpu = torch.zeros((), device=device, dtype=torch.long)
    stop_flag = torch.zeros((1,), device=device, dtype=torch.uint8)
    log_steps_in_win = 0
    log_dp_in_win = 0
    win_train_sec = 0.0
    win_train_pos = 0

    # Precompute static branchless topk pack size for EMA magnet (adapts cleanly to 2v2 mixed seating!)
    est_mag_k = int(
        math.ceil(
            n_synth * collector.seat_layout.expected_learner_frac
            + 6.0 * math.sqrt(max(1, n_synth) * 0.25)
        )
    )
    mag_k_cand = min(cfg.minibatch_size, ((est_mag_k + 63) // 64) * 64)
    mag_k: int = mag_k_cand if (cfg.minibatch_size >= 256 and mag_k_cand <= int(cfg.minibatch_size * 0.88)) else cfg.minibatch_size

    use_aux_v13 = (float(cfg.w_aux_hand_pts) > 0.0) or (float(cfg.w_aux_moon_brier) > 0.0)
    clip_params = list(train_model.parameters()) + (
        list(train_aux_heads.parameters()) if train_aux_heads is not None else []
    )

    while step < cfg.total_steps:
        if cfg.max_wall_minutes > 0.0:
            if world_size == 1:
                if (time.perf_counter() - t_wall0) / 60.0 >= cfg.max_wall_minutes:
                    print(
                        f"[v12] Reached max_wall_minutes={cfg.max_wall_minutes:.1f}; stopping cleanly at step={step}",
                        flush=True,
                    )
                    break
            elif (
                step == start_step
                or (step % 8 == 0)
                or (step % max(1, cfg.eval_every) == 0)
                or (step % max(1, cfg.ckpt_every) == 0)
            ):
                if is_main:
                    stop_flag.fill_(1 if ((time.perf_counter() - t_wall0) / 60.0 >= cfg.max_wall_minutes) else 0)
                dist.broadcast(stop_flag, src=0)
                if int(stop_flag.item()) != 0:
                    if is_main:
                        print(
                            f"[v12] Reached max_wall_minutes={cfg.max_wall_minutes:.1f}; "
                            f"stopping cleanly across all {world_size} ranks at step={step}",
                            flush=True,
                        )
                    break

        # Refresh fresh on-GPU self-play + PFSP League + Human-Clone Zoo rollout when needed
        if rollout_buf is None or rollout_steps_used >= cfg.steps_per_rollout or (rollout_cursor + n_synth > rollout_buf["N"]):
            if async_mgr is not None:
                if rollout_buf is not None:
                    async_mgr.mark_consumed()
                if not async_mgr.has_pending:
                    ls0 = league.load_random_into_shadow(
                        shadow_template, device, np_rng, compile_shadow=cfg.compile_env
                    )
                    async_mgr.launch_next(ls0, amp_dtype=amp_dtype, profile=False)
                rollout_buf, wait_ms = async_mgr.take_ready()
                last_zoo_u = float(rollout_buf.get("learner_u_zoo", last_zoo_u))
                last_human_u = float(rollout_buf.get("human_u", last_human_u))
                last_league_u = float(rollout_buf.get("league_u", last_league_u))
                if collector.n_league > 0 and len(league) > 0:
                    league.record_outcome(last_league_u)
                r_sec = float(rollout_buf["rollout_sec"])
                r_hands = int(rollout_buf["B"]) * world_size
                tot_rollout_sec += r_sec
                tot_hands += r_hands
                n_rollouts += 1
                if n_rollouts == 1 and collector.n_league > 0 and cfg.compile_env and device.type == "cuda":
                    warm_idx = torch.arange(collector.n_league, device=device, dtype=torch.long)
                    warm_inp = gather_rollout_minibatch(rollout_buf, warm_idx, tb)["inp"]
                    league.prewarm_shadow(shadow_template, device, warm_inp, amp_dtype, compile_shadow=True)
                if n_rollouts > 1:
                    ss_rollout_sec += r_sec
                    ss_hands += r_hands
                    ss_rollout_wait_ms += wait_ms
                    ss_rollout_wait_n += 1
                if rollout_buf.get("rollout_profile_ms") is not None and prof_rollout_ms is None and is_main:
                    prof_rollout_ms = rollout_buf["rollout_profile_ms"]
                    r_tot_ms = sum(prof_rollout_ms.values())
                    print(
                        f"[v12 profile rollout#2 async] B={rollout_buf['B']} total={r_tot_ms:.1f}ms "
                        f"wait={wait_ms:.2f}ms ({rollout_buf['hands_per_sec']:,.0f} hands/s) | {json.dumps(prof_rollout_ms)}",
                        flush=True,
                    )
                # Prefetch next rollout asynchronously on `rollout_stream` while learner trains on current buffer!
                if step + cfg.steps_per_rollout < cfg.total_steps:
                    next_ls = league.load_random_into_shadow(
                        shadow_template, device, np_rng, compile_shadow=cfg.compile_env
                    )
                    do_next_prof = bool(cfg.profile_steady and is_main and device.type == "cuda" and n_rollouts == 1)
                    async_mgr.launch_next(next_ls, amp_dtype=amp_dtype, profile=do_next_prof)
            else:
                league_shadow = league.load_random_into_shadow(
                    shadow_template, device, np_rng, compile_shadow=cfg.compile_env
                )
                do_r_prof = bool(cfg.profile_steady and is_main and device.type == "cuda" and n_rollouts == 1)
                rollout_buf = collector.collect(
                    model,
                    oracle_critic,
                    league_shadow,
                    amp_dtype=amp_dtype,
                    generator=gen,
                    profile=do_r_prof,
                    ema_magnet=ema_magnet,
                )
                last_zoo_u = float(rollout_buf.get("learner_u_zoo", last_zoo_u))
                last_human_u = float(rollout_buf.get("human_u", last_human_u))
                last_league_u = float(rollout_buf.get("league_u", last_league_u))
                if collector.n_league > 0 and len(league) > 0:
                    league.record_outcome(last_league_u)
                r_sec = float(rollout_buf["rollout_sec"])
                r_hands = int(rollout_buf["B"]) * world_size
                tot_rollout_sec += r_sec
                tot_hands += r_hands
                n_rollouts += 1
                if n_rollouts == 1 and collector.n_league > 0 and cfg.compile_env and device.type == "cuda":
                    # Pre-compile league shadow on exact `n_league` shape during warmup (zero stall at step=100!)
                    warm_idx = torch.arange(collector.n_league, device=device, dtype=torch.long)
                    warm_inp = gather_rollout_minibatch(rollout_buf, warm_idx, tb)["inp"]
                    league.prewarm_shadow(shadow_template, device, warm_inp, amp_dtype, compile_shadow=True)
                if n_rollouts > 1:
                    ss_rollout_sec += r_sec
                    ss_hands += r_hands
                if do_r_prof and rollout_buf.get("rollout_profile_ms") is not None:
                    prof_rollout_ms = rollout_buf["rollout_profile_ms"]
                    r_tot_ms = sum(prof_rollout_ms.values())
                    print(
                        f"[v12 profile rollout#2] B={rollout_buf['B']} total={r_tot_ms:.1f}ms "
                        f"({rollout_buf['hands_per_sec']:,.0f} hands/s) | {json.dumps(prof_rollout_ms)}",
                        flush=True,
                    )
            rollout_perm = torch.randperm(rollout_buf["N"], device=device, generator=gen)
            rollout_cursor = 0
            rollout_steps_used = 0

        step += 1
        rollout_steps_used += 1

        # Update cosine LR + annealable v10 distillation weight
        lr_cur = _cosine_lr(step, cfg.total_steps, eff_warmup, eff_lr, eff_lr_min)
        for pg in opt.param_groups:
            pg["lr"] = lr_cur
        prog = min(1.0, step / float(max(1, cfg.total_steps)))
        w_distill = cfg.w_distill_end + 0.5 * (cfg.w_distill_start - cfg.w_distill_end) * (1.0 + math.cos(math.pi * prog))

        do_t_prof = bool(cfg.profile_steady and is_main and device.type == "cuda" and (prof_win_start <= step <= prof_win_end))

        def _tmark() -> torch.cuda.Event | None:
            if not do_t_prof:
                return None
            ev = torch.cuda.Event(enable_timing=True)
            ev.record()
            return ev

        def _trec(name: str, ev0: torch.cuda.Event | None) -> torch.cuda.Event | None:
            if not do_t_prof or ev0 is None:
                return None
            ev1 = torch.cuda.Event(enable_timing=True)
            ev1.record()
            prof_train_events.append((name, ev0, ev1))
            return ev1

        t_tr0 = time.perf_counter()
        ev_t0 = _tmark()

        # Gather minibatch (static size `cfg.minibatch_size` = synth + real PlayOK train blend!)
        assert rollout_perm is not None
        mb_idx = rollout_perm[rollout_cursor : rollout_cursor + n_synth]
        rollout_cursor += n_synth
        mb = gather_rollout_minibatch(rollout_buf, mb_idx, tb)

        # Blend real PlayOK `--split train` / `--human-train-jsonl` states into the same static-size minibatch!
        if n_real > 0 and playok_train is not None:
            assert _zeros_real_bool is not None and _zeros_real_f32 is not None and _zeros_real_52 is not None
            rb = playok_train.sample(n_real, qs_oversample=cfg.real_qs_oversample, generator=gen)
            inp = concat_v4_inputs([mb["inp"], rb["inp"]])
            owner = torch.cat([mb["owner"], rb["owner"]], dim=0)
            dom_mask = torch.cat([mb["dom_mask"], rb["dom_mask"]], dim=0)
            trick_idx = torch.cat([mb["trick_idx"], rb["trick_idx"]], dim=0)
            action = torch.cat([mb["action"], rb["action"]], dim=0)
            target_u01 = torch.cat([mb["target_u01"], rb["target_u01"]], dim=0)
            ctx_h = torch.cat([mb["ctx_h"], rb["octx_h"]], dim=0)
            ctx_th = torch.cat([mb["ctx_th"], rb["octx_th"]], dim=0)
            ctx_cw = torch.cat([mb["ctx_cw"], rb["octx_cw"]], dim=0)
            ctx_qc = torch.cat([mb["ctx_qc"], rb["octx_qc"]], dim=0)
            ctx_qb = torch.cat([mb["ctx_qb"], rb["octx_qb"]], dim=0)
            scores_rel: torch.Tensor | None = (
                torch.cat([mb["scores_rel"], rb["scores_rel"]], dim=0)
                if (mb["scores_rel"] is not None and rb["scores_rel"] is not None)
                else None
            )
            target_score_mb: torch.Tensor | None = (
                torch.cat([mb["target_score"], rb["target_score"]], dim=0)
                if (mb["target_score"] is not None and rb["target_score"] is not None)
                else None
            )
            hearts_rel = torch.cat([mb["hearts_rel"], rb["hearts_rel"]], dim=0)
            queen_rel = torch.cat([mb["queen_rel"], rb["queen_rel"]], dim=0)
            # Zero out PPO / R-NaD / v10-distill masks on real PlayOK rows so policy stays purely GM!
            is_learner = torch.cat([mb["is_learner"], _zeros_real_bool], dim=0)
            is_synth = _is_synth_static
            logp_old = torch.cat([mb["logp_old"], _zeros_real_f32], dim=0)
            adv = torch.cat([mb["adv"], _zeros_real_f32], dim=0)
            anchor_logp = torch.cat([mb["anchor_logp"], _zeros_real_52], dim=0)
            v10_pol = torch.cat([mb["v10_pol"], _zeros_real_52], dim=0)
            if use_aux_v13 and mb["raw_pts_rel"] is not None and mb["eff_pts_rel"] is not None:
                q_rb_l = rb["queen_rel"].long().clamp(0, 3)
                q_oh_rb = F.one_hot(q_rb_l, 4).float()
                raw_rb = (rb["hearts_rel"].float() + 13.0 * q_oh_rb) / 26.0
                is_m_rb = rb["hearts_rel"].gather(1, q_rb_l.unsqueeze(1)).squeeze(1) >= 13
                eff_rb = torch.where(is_m_rb.unsqueeze(1), 1.0 - q_oh_rb, raw_rb)
                raw_pts_rel: torch.Tensor | None = torch.cat([mb["raw_pts_rel"], raw_rb], dim=0)
                eff_pts_rel: torch.Tensor | None = torch.cat([mb["eff_pts_rel"], eff_rb], dim=0)
                moon_minus26: torch.Tensor | None = (
                    torch.cat([mb["moon_minus26"], rb["moon_minus26"]], dim=0)
                    if (mb["moon_minus26"] is not None and rb["moon_minus26"] is not None)
                    else None
                )
            else:
                raw_pts_rel = None
                eff_pts_rel = None
                moon_minus26 = None
        else:
            inp = mb["inp"]
            owner = mb["owner"]
            dom_mask = mb["dom_mask"]
            trick_idx = mb["trick_idx"]
            action = mb["action"]
            target_u01 = mb["target_u01"]
            ctx_h = mb["ctx_h"]
            ctx_th = mb["ctx_th"]
            ctx_cw = mb["ctx_cw"]
            ctx_qc = mb["ctx_qc"]
            ctx_qb = mb["ctx_qb"]
            scores_rel = mb["scores_rel"]
            target_score_mb = mb["target_score"]
            hearts_rel = mb["hearts_rel"]
            queen_rel = mb["queen_rel"]
            is_learner = mb["is_learner"]
            is_synth = _is_synth_static
            logp_old = mb["logp_old"]
            adv = mb["adv"]
            anchor_logp = mb["anchor_logp"]
            v10_pol = mb["v10_pol"]
            raw_pts_rel = mb["raw_pts_rel"]
            eff_pts_rel = mb["eff_pts_rel"]
            moon_minus26 = mb["moon_minus26"]

        # Zero-cost post-trick-0 C<->D suit-symmetry augmentation (50% flip where trick_idx >= 1)
        if cfg.cd_symmetry_aug:
            flip = (torch.rand((cfg.minibatch_size,), device=device, generator=gen) < 0.5) & (trick_idx >= 1)
            inp, action, anchor_logp, v10_pol, owner, dom_mask = swap_cd_v4_inputs(
                inp, flip, action=action, anchor_logp=anchor_logp, v10_pol=v10_pol,
                owner=owner, dom_mask=dom_mask, core=swap_cd_core,
            )
        ev_t1 = _trec("gather_aug", ev_t0)

        # Forward + multi-task losses
        train_model.train()
        if train_aux_heads is not None:
            train_aux_heads.train()
        opt.zero_grad(set_to_none=True)
        if live_base_u_cb is not None and scores_rel is not None and target_score_mb is not None:
            live_base_u_cb.set_context(scores_rel, ctx_h, ctx_th, ctx_cw, ctx_qc, ctx_qb, target_score_mb)
            with ac_ctx:
                out = normalize_v4_output(train_model(inp, policy_only=False, base_u_fn=live_base_u_cb))
        else:
            with ac_ctx:
                out = normalize_v4_output(train_model(inp, policy_only=False))
        ev_t2 = _trec("model_fwd", ev_t1)

        # --- (A) Capacity-constrained Implicit-Diff Sinkhorn + Exact-DP Belief Loss + Q♠-Owner Aux ---
        bel_156 = out.belief_logits.float().reshape(-1, 156)
        loss_bel_sk, sk_marg, free_m = sinkhorn_fn(bel_156, owner, dom_mask)

        # Explicit Q♠-owner CE + Brier auxiliary loss on ambiguous Q♠ states (branchless, zero host sync!)
        qs_m = free_m[:, QS_INDEX].float()
        qs_denom = qs_m.sum().clamp_min(1.0)
        p_qs = sk_marg[:, QS_INDEX, :].clamp_min(1e-8)
        own_qs = owner[:, QS_INDEX].long().clamp(0, 2)
        qs_ce_row = -torch.log(p_qs.gather(1, own_qs.unsqueeze(1)).squeeze(1))
        qs_br_row = (p_qs - F.one_hot(own_qs, 3).float()).square().sum(dim=1)
        loss_qs_aux = ((qs_ce_row + qs_br_row) * qs_m).sum() / qs_denom

        # Mild L2 penalty on ambiguous-card belief logits (prevents ±15 overconfident NLL blowup on unseen humans)
        if cfg.belief_logit_l2 > 0.0:
            bel_free_f = free_m.float().unsqueeze(2)
            loss_bel_l2 = (bel_156.view(-1, 52, 3).square() * bel_free_f).sum() / (
                bel_free_f.sum().clamp_min(1.0) * 3.0
            )
        else:
            loss_bel_l2 = bel_156.new_zeros(())
        ev_t3 = _trec("sinkhorn_qs", ev_t2)

        # Periodic Exact-DP Gibbs Belief Loss (exact Rust `neural_belief.rs` partition function!)
        ran_dp = cfg.exact_dp_every > 0 and cfg.w_belief_exact_dp > 0.0 and (step % cfg.exact_dp_every == 0)
        if ran_dp:
            t_dp0 = time.perf_counter()
            n_dp = min(cfg.exact_dp_rows, cfg.minibatch_size)
            dp_idx = torch.randperm(cfg.minibatch_size, device=device, generator=gen)[:n_dp]
            _, dp_info = exact_dp_belief_loss_gpu(
                bel_156[dp_idx], owner[dp_idx], dom_mask[dp_idx], return_marginals=False
            )
            loss_bel_dp = dp_info["per_card_nll_tensor"]
            tot_dp_sec += time.perf_counter() - t_dp0
        else:
            loss_bel_dp = bel_156.new_zeros(())
        ev_t4 = _trec("exact_dp", ev_t3)

        # --- (B) 149-dim Factored Outcome NLL + 5-Class Moon Aux + Direct Match-Utility MSE + v13 Aux Heads ---
        # Forensic PlayOK moon-defense upweighting: one opponent holds ALL >=4 taken points so far
        # (and nobody else has taken a point). Branchless, zero host sync!
        pts_done = ctx_h.to(torch.int32) + torch.where(
            ctx_qc.unsqueeze(1) == tb.arange4[None, :], 13, 0
        )
        tot_pts_done = pts_done.sum(dim=1)
        is_opp_moon_threat = (tot_pts_done >= 4) & (pts_done[:, 1:].max(dim=1).values == tot_pts_done)
        mt_w = (
            torch.where(is_opp_moon_threat, float(cfg.moon_threat_weight), 1.0)
            if cfg.moon_threat_weight != 1.0
            else torch.ones_like(tot_pts_done, dtype=torch.float32)
        )
        mt_denom = mt_w.sum().clamp_min(1.0)

        val_logits = out.value_logits.float()
        val_nll_row = value_loss_fn(
            val_logits,
            ctx_h, ctx_th, ctx_cw, ctx_qc, ctx_qb,
            hearts_rel, queen_rel,
        )
        loss_val_nll = (val_nll_row * mt_w).sum() / mt_denom

        # P0-2: Strictly proper masked NLL on LIVE value_logits[:, :5] (NO 4x moon-positive bias!)
        is_moon_h = hearts_rel.gather(1, queen_rel.clamp(0, 3).unsqueeze(1)).squeeze(1) >= 13
        moon_cls = torch.where(is_moon_h, queen_rel.clamp(0, 3) + 1, 0)
        class_allowed = raw_value_loss_fn.compute_class_allowed(ctx_h, ctx_th, ctx_cw, ctx_qc, ctx_qb)
        masked_m_logits = val_logits[:, :5].masked_fill(~class_allowed, -1e9)
        moon_ce_raw = F.cross_entropy(masked_m_logits, moon_cls, reduction="none")
        loss_moon_aux = (moon_ce_raw * mt_w).sum() / mt_denom
        loss_util_mse = ((out.utility_pred.float() - target_u01.float()).square().mean(dim=1) * mt_w).sum() / mt_denom

        if use_aux_v13:
            if raw_pts_rel is None or eff_pts_rel is None:
                q_oh_cur = F.one_hot(queen_rel.long().clamp(0, 3), 4).float()
                raw_pts_rel = (hearts_rel.float() + 13.0 * q_oh_cur) / 26.0
                eff_pts_rel = torch.where(is_moon_h.unsqueeze(1), 1.0 - q_oh_cur, raw_pts_rel)
            u_res_f = (
                out.utility_residual.float()
                if out.utility_residual is not None
                else out.utility_pred.float()
            )
            loss_aux_pts, loss_aux_moon_br = compute_v13_aux_value_losses(
                train_aux_heads,
                val_logits,
                u_res_f,
                inp.score_ctx,
                raw_pts_rel,
                eff_pts_rel,
                moon_cls,
                mt_w,
                class_allowed=class_allowed,
                moon_minus26_target=moon_minus26,
            )
        else:
            loss_aux_pts = val_logits.new_zeros(())
            loss_aux_moon_br = val_logits.new_zeros(())
        ev_t5 = _trec("val_util", ev_t4)

        # --- (C) Policy Loss: Compiled EMA Magnet + On-Policy PPO/GAE + Annealed v10 Distill ---
        pol_f = out.policy_logits.float()
        legal = inp.legal_mask
        inv_t = 1.0 / max(1e-4, float(cfg.explore_temp))
        logp_all = F.log_softmax((pol_f * inv_t).masked_fill(~legal, -1e9), dim=1)
        p_all = logp_all.exp() * legal.float()

        lrn_f = is_learner.float()
        n_lrn = lrn_f.sum().clamp_min(1.0)
        lrn_w = lrn_f * mt_w
        n_lrn_w = lrn_w.sum().clamp_min(1.0)

        # Iterative MMD / R-NaD KL regularization KL(pi_theta || pi_mag) via compiled BF16 ema_magnet
        if cfg.w_rnad_kl > 0.0:
            if ema_magnet_run is not None:
                if mag_k < cfg.minibatch_size:
                    _, mag_idx = torch.topk(is_learner.to(torch.int8), k=mag_k, sorted=False)
                    with torch.no_grad(), ac_ctx:
                        mag_logits_sub = ema_magnet_run(slice_v4_inputs(inp, mag_idx))
                    leg_sub = legal[mag_idx]
                    mag_logp_sub = F.log_softmax((mag_logits_sub.float() * inv_t).masked_fill(~leg_sub, -1e9), dim=1)
                    kl_sub = (p_all[mag_idx] * (logp_all[mag_idx] - mag_logp_sub).masked_fill(~leg_sub, 0.0)).sum(dim=1)
                    lrn_w_sub = lrn_w[mag_idx]
                    loss_rnad_kl = (kl_sub * lrn_w_sub).sum() / lrn_w_sub.sum().clamp_min(1.0)
                else:
                    with torch.no_grad(), ac_ctx:
                        mag_logits = ema_magnet_run(inp)
                    mag_logp = F.log_softmax((mag_logits.float() * inv_t).masked_fill(~legal, -1e9), dim=1)
                    kl_row = (p_all * (logp_all - mag_logp).masked_fill(~legal, 0.0)).sum(dim=1)
                    loss_rnad_kl = (kl_row * lrn_w).sum() / n_lrn_w
            else:
                kl_row = (p_all * (logp_all - anchor_logp).masked_fill(~legal, 0.0)).sum(dim=1)
                loss_rnad_kl = (kl_row * lrn_w).sum() / n_lrn_w
        else:
            loss_rnad_kl = pol_f.new_zeros(())
        ev_t6 = _trec("ema_magnet", ev_t5)

        if step > cfg.oracle_warmup_steps:
            if cfg.trick_stratified_adv:
                adv_norm = trick_stratified_normalize_adv(adv, is_learner, trick_idx, clip=5.0)
            else:
                adv_mean = (adv * lrn_f).sum() / n_lrn
                adv_var = (((adv - adv_mean) ** 2) * lrn_f).sum() / n_lrn
                adv_std = adv_var.clamp_min(1e-8).sqrt()
                adv_norm = ((adv - adv_mean) / adv_std).clamp(-5.0, 5.0)
            logp_new = logp_all.gather(1, action.unsqueeze(1)).squeeze(1)
            ratio = torch.exp((logp_new - logp_old).clamp(-10.0, 10.0))
            surr1 = ratio * adv_norm
            surr2 = ratio.clamp(1.0 - cfg.ppo_clip, 1.0 + cfg.ppo_clip) * adv_norm
            loss_ppo = -(torch.minimum(surr1, surr2) * lrn_w).sum() / n_lrn_w
        else:
            loss_ppo = pol_f.new_zeros(())

        ent_row = -(p_all * logp_all.masked_fill(~legal, 0.0)).sum(dim=1)
        mean_ent = (ent_row * lrn_f).sum() / n_lrn

        nf_synth_f = (is_synth & (legal.sum(dim=1) >= 2)).float()
        if w_distill > 0.0:
            # Attenuate v10 distill (0.25x) on opp moon-threat states where v10 collapses (32.7% Top-1)
            dist_w = nf_synth_f * torch.where(is_opp_moon_threat, 0.25, 1.0)
            kl_v10_row = DistillationLossV4.masked_kl_divergence(pol_f, v10_pol, legal)
            loss_distill = (kl_v10_row * dist_w).sum() / dist_w.sum().clamp_min(1.0)
        else:
            loss_distill = pol_f.new_zeros(())

        # v14 Search-Calibrated frozen warm-start policy-logit KL anchor: mode-covering forward KL
        # KL(p_ws || p_theta) prevents 1-ply PPO over-sharpening from degrading PIMC root prior while
        # belief & value/utility heads train freely on the refreshed GM PlayOK corpus + mixed league.
        if cfg.w_anchor_policy_kl > 0.0 and ws_anchor_run is not None:
            with torch.no_grad(), ac_ctx:
                ws_anc_logits = ws_anchor_run(inp)
            kl_ws_row = DistillationLossV4.masked_kl_divergence(
                pol_f, ws_anc_logits, legal, temperature=max(1e-4, float(cfg.anchor_policy_temp))
            )
            loss_anchor_pol = (kl_ws_row * nf_synth_f).sum() / nf_synth_f.sum().clamp_min(1.0)
        else:
            loss_anchor_pol = pol_f.new_zeros(())

        total_loss = (
            cfg.w_belief_sinkhorn * loss_bel_sk
            + cfg.w_belief_exact_dp * loss_bel_dp
            + cfg.w_qs_aux * loss_qs_aux
            + cfg.belief_logit_l2 * loss_bel_l2
            + cfg.w_moon_aux * loss_moon_aux
            + cfg.w_value_nll * loss_val_nll
            + cfg.w_utility_mse * loss_util_mse
            + cfg.w_aux_hand_pts * loss_aux_pts
            + cfg.w_aux_moon_brier * loss_aux_moon_br
            + cfg.w_ppo * loss_ppo
            + cfg.w_rnad_kl * loss_rnad_kl
            + w_distill * loss_distill
            + cfg.w_anchor_policy_kl * loss_anchor_pol
            - cfg.w_entropy * mean_ent
        )
        ev_t7 = _trec("ppo_distill", ev_t6)

        # Async NaN tracker + Backward + Fused AdamW + In-Place FP8-Safe EMA Magnet
        nan_gpu.add_((~torch.isfinite(total_loss.detach())).long())
        total_loss.backward()
        torch.nn.utils.clip_grad_norm_(clip_params, cfg.grad_clip)
        opt.step()
        if ema_dst_params:
            _foreach_lerp_safe(ema_dst_params, ema_src_params, 1.0 - float(cfg.ema_magnet_decay))
        ev_t8 = _trec("bwd_opt_ema", ev_t7)

        # Update training-only PerfectDou Oracle Critic on unbiased terminal MC WTA targets!
        if train_oracle is not None and opt_oracle is not None and mb["oracle_x"] is not None:
            train_oracle.train()
            opt_oracle.zero_grad(set_to_none=True)
            ox = mb["oracle_x"].to(amp_dtype if amp_dtype is not None else torch.float32)
            with ac_ctx:
                v_orc = train_oracle(ox).float()
            loss_orc = (v_orc - mb["target_u01_mc"].float()).square().mean()
            loss_orc.backward()
            torch.nn.utils.clip_grad_norm_(train_oracle.parameters(), 2.0)
            opt_oracle.step()
        _trec("oracle_step", ev_t8)

        if do_t_prof:
            prof_train_steps += 1
            if step == prof_win_end or step == cfg.total_steps:
                torch.cuda.synchronize(device)
                for name, e0, e1 in prof_train_events:
                    prof_train_acc[name] += float(e0.elapsed_time(e1))
                prof_train_events.clear()
                denom_p = float(max(1, prof_train_steps))
                prof_train_summary = {k: round(v / denom_p, 2) for k, v in prof_train_acc.items()}
                tot_ms_step = sum(prof_train_summary.values())
                print(
                    f"[v12 profile train steps {prof_win_start}..{step}] MB={cfg.minibatch_size} "
                    f"mean={tot_ms_step:.2f}ms/step ({cfg.minibatch_size / max(1e-6, tot_ms_step / 1e3):,.0f} pos/s) | "
                    f"{json.dumps(prof_train_summary)}",
                    flush=True,
                )

        # Sync only at warmup steps (step<=2) and logging boundaries to preserve full GPU pipelining!
        is_log_step = (step % cfg.log_every == 0) or (step == cfg.total_steps)
        if device.type == "cuda" and (step <= 2 or is_log_step):
            torch.cuda.synchronize(device)
        dt_step = time.perf_counter() - t_tr0
        tot_train_sec += dt_step
        tot_train_pos += cfg.minibatch_size * world_size
        if step == 2 and is_main:
            print(
                f"[v12] warmup complete: rollout1={tot_rollout_sec:.2f}s steps1-2={tot_train_sec:.2f}s "
                f"(steady-state timers start now)",
                flush=True,
            )
        if step > 2:
            ss_train_sec += dt_step
            ss_train_pos += cfg.minibatch_size * world_size
            win_train_sec += dt_step
            win_train_pos += cfg.minibatch_size * world_size

        # Accumulate detached scalar metrics on GPU (zero per-step .item() syncs!)
        metrics_gpu["loss"].add_(total_loss.detach())
        metrics_gpu["bel_sk"].add_(loss_bel_sk.detach())
        if ran_dp:
            metrics_gpu["bel_dp"].add_(loss_bel_dp.detach())
            log_dp_in_win += 1
        metrics_gpu["qs_aux"].add_(loss_qs_aux.detach())
        metrics_gpu["moon_aux"].add_(loss_moon_aux.detach())
        metrics_gpu["aux_pts"].add_(loss_aux_pts.detach())
        metrics_gpu["aux_moon_br"].add_(loss_aux_moon_br.detach())
        metrics_gpu["ppo"].add_(loss_ppo.detach())
        metrics_gpu["rnad_kl"].add_(loss_rnad_kl.detach())
        metrics_gpu["distill"].add_(loss_distill.detach())
        metrics_gpu["anchor_pol"].add_(loss_anchor_pol.detach())
        metrics_gpu["val_nll"].add_(loss_val_nll.detach())
        metrics_gpu["util_mse"].add_(loss_util_mse.detach())
        metrics_gpu["ent"].add_(mean_ent.detach())
        log_steps_in_win += 1

        # Push frozen snapshot to Historical League Pool (pinned non-blocking D2H copy!)
        if cfg.league_snapshot_every > 0 and (step % cfg.league_snapshot_every == 0):
            league.push(model)
            if is_main:
                print(f"[v12] Pushed league snapshot at step={step} (pool_size={len(league)})", flush=True)

        # Periodic throughput + loss logging (single host sync every `log_every` steps)
        if is_main and is_log_step:
            nan_count = int(nan_gpu.item())
            denom_w = float(max(1, log_steps_in_win))
            m_avg = {k: float(metrics_gpu[k].item()) / denom_w for k in metric_keys}
            if log_dp_in_win > 0:
                m_avg["bel_dp"] = float(metrics_gpu["bel_dp"].item()) / float(log_dp_in_win)
            train_pps = (win_train_pos / max(1e-6, win_train_sec)) if win_train_pos > 0 else (tot_train_pos / max(1e-6, tot_train_sec))
            hands_ps = (ss_hands / max(1e-6, ss_rollout_sec)) if ss_hands > 0 else (tot_hands / max(1e-6, tot_rollout_sec))
            vram_gb = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0
            peak_bf16_cluster = per_gpu_peak_bf16 * world_size
            mfu_bf16_pct = (train_pps * arch_meta["train_mflops"] * 1e6) / peak_bf16_cluster * 100.0
            if fp8_active:
                peak_fp8_cluster = per_gpu_peak_fp8 * world_size
                mfu_fp8_pct = (train_pps * arch_meta["train_mflops"] * 1e6) / peak_fp8_cluster * 100.0
                mfu_s = f"{mfu_bf16_pct:.1f}%({mfu_fp8_pct:.1f}%fp8)"
            else:
                mfu_s = f"{mfu_bf16_pct:.1f}%"
            dp_s = f"{m_avg['bel_dp']:.4f}" if log_dp_in_win > 0 else "n/a"
            aux_s = (
                f" pts={m_avg['aux_pts']:.4f} mbr={m_avg['aux_moon_br']:.4f} hu={last_human_u:.3f}"
                if (use_aux_v13 or collector.use_v13_human_zoo)
                else ""
            )
            anc_s = f" anc_kl={m_avg['anchor_pol']:.4f}" if cfg.w_anchor_policy_kl > 0.0 else ""
            print(
                f"step {step:5d}/{cfg.total_steps} | lr={lr_cur:.2e} | "
                f"loss={m_avg['loss']:.4f} bel_sk={m_avg['bel_sk']:.4f} "
                f"bel_dp={dp_s} qs={m_avg['qs_aux']:.4f} "
                f"u_mse={m_avg['util_mse']:.5f} ppo={m_avg['ppo']:.4f} "
                f"kl={m_avg['rnad_kl']:.4f} dist={m_avg['distill']:.4f}{anc_s}{aux_s} | "
                f"hands/s={hands_ps:,.0f} train_pos/s={train_pps:,.0f} MFU={mfu_s} VRAM={vram_gb:.2f}GB",
                flush=True,
            )
            for t_m in metrics_gpu.values():
                t_m.zero_()
            log_steps_in_win = 0
            log_dp_in_win = 0
            win_train_sec = 0.0
            win_train_pos = 0

        # Live Distributed Eval Hook + Best Checkpoint Save (all ranks participate -> N× faster, zero idle GPUs!)
        do_eval = (step % cfg.eval_every == 0) or (step == cfg.total_steps)
        if do_eval:
            ev = evaluate_v12_model(
                model,
                self_val,
                playok_val,
                amp_dtype=amp_dtype,
                world_size=world_size,
                has_playok_val=has_playok_val,
                total_playok_val_hands=total_playok_val_hands,
                util_table=util_table,
                rules_id=cfg.rules_id,
            )
            if is_main:
                ev["step"] = step
                eval_history.append(ev)

                sv = ev["self_val"]
                sv_qbr = 0.0 if math.isnan(sv["qs_brier"]) else sv["qs_brier"]
                if "playok_val" in ev:
                    pv = ev["playok_val"]
                    pv_qbr = 0.0 if math.isnan(pv["qs_brier"]) else pv["qs_brier"]
                    bv_score = pv["dp_nll"] + 0.5 * pv_qbr + 0.35 * sv["dp_nll"] + 5.0 * sv["util_mse"]
                else:
                    bv_score = sv["dp_nll"] + 0.5 * sv_qbr + 5.0 * sv["util_mse"]

                # Policy-aware checkpoint selection: reward higher learner WTA winrate vs zoo/human/league
                pol_bonus = 0.0
                if n_rollouts > 0:
                    if collector.use_v13_human_zoo or collector.n_human > 0:
                        pol_bonus = (
                            0.6 * (last_human_u - 0.25)
                            + 0.4 * (last_league_u - 0.25)
                            + 0.5 * (last_zoo_u - 0.25)
                        )
                    else:
                        pol_bonus = 1.0 * (last_zoo_u - 0.25)
                score = bv_score - pol_bonus
                ev["rollout_policy"] = {
                    "zoo_u": round(last_zoo_u, 4),
                    "human_u": round(last_human_u, 4),
                    "league_u": round(last_league_u, 4),
                }
                ev["selection_score"] = round(score, 6)

                tag = ""
                if score < best_score:
                    best_score = score
                    tag = " *BEST*"
                    ckpt_saver.save(
                        {
                            "step": step,
                            "best_score": best_score,
                            "arch": cfg.arch,
                            "arch_meta": arch_meta,
                            "cfg": asdict(cfg),
                            "model": _plain_state_dict(model),
                            "oracle": _plain_state_dict(oracle_critic) if oracle_critic is not None else None,
                            "aux_heads": _plain_state_dict(aux_heads) if aux_heads is not None else None,
                            "eval": ev,
                            "v10_baselines": v10_base,
                            "playok_info": playok_info,
                        },
                        out_dir / "best_v12.pt",
                    )
                print(f"[v12 eval step={step:5d}]{tag} {json.dumps(ev)}", flush=True)

        if is_main and ((step % cfg.ckpt_every == 0) or (step == cfg.total_steps)):
            ckpt_saver.save(
                {
                    "step": step,
                    "best_score": best_score,
                    "arch": cfg.arch,
                    "arch_meta": arch_meta,
                    "cfg": asdict(cfg),
                    "model": _plain_state_dict(model),
                    "ema_magnet": _plain_state_dict(ema_magnet) if ema_magnet is not None else None,
                    "league": league.state_dict(),
                    "league_pfsp": league.pfsp.state_dict(),
                    "opt": opt.state_dict(),
                    "oracle": _plain_state_dict(oracle_critic) if oracle_critic is not None else None,
                    "aux_heads": _plain_state_dict(aux_heads) if aux_heads is not None else None,
                    "opt_oracle": opt_oracle.state_dict() if opt_oracle is not None else None,
                    "eval_history": eval_history,
                    "v10_baselines": v10_base,
                    "playok_info": playok_info,
                },
                out_dir / "latest_v12.pt",
                post_hook=commit_fn,
            )

    # Drain any prefetched async rollout & background checkpoint writer before summary & DDP teardown
    if async_mgr is not None and async_mgr.has_pending:
        async_mgr.take_ready()
    if is_main:
        ckpt_saver.flush()

    wall_sec = time.perf_counter() - t_wall0
    nan_count = int(nan_gpu.item())
    train_pps = (ss_train_pos / max(1e-6, ss_train_sec)) if ss_train_pos > 0 else (tot_train_pos / max(1e-6, tot_train_sec))
    hands_ps = (ss_hands / max(1e-6, ss_rollout_sec)) if ss_hands > 0 else (tot_hands / max(1e-6, tot_rollout_sec))
    cum_train_pps = tot_train_pos / max(1e-6, tot_train_sec)
    cum_hands_ps = tot_hands / max(1e-6, tot_rollout_sec)
    vram_gb = (torch.cuda.max_memory_allocated(device) / (1024 ** 3)) if device.type == "cuda" else 0.0
    peak_bf16_cluster = per_gpu_peak_bf16 * world_size
    peak_fp8_cluster = per_gpu_peak_fp8 * world_size
    mfu_bf16_pct = (train_pps * arch_meta["train_mflops"] * 1e6) / peak_bf16_cluster * 100.0
    mfu_fp8_pct = (train_pps * arch_meta["train_mflops"] * 1e6) / peak_fp8_cluster * 100.0
    mean_wait_ms = (ss_rollout_wait_ms / float(ss_rollout_wait_n)) if ss_rollout_wait_n > 0 else 0.0

    summary = {
        "arch": cfg.arch,
        "arch_meta": arch_meta,
        "world_size": world_size,
        "steps_completed": step,
        "rollouts_collected": n_rollouts,
        "total_hands": tot_hands,
        "total_train_positions": tot_train_pos,
        "effective_lr": eff_lr,
        "effective_warmup_steps": eff_warmup,
        "fp8": fp8_info,
        "sdpa": sdpa_info,
        "async_rollout": bool(cfg.async_rollout),
        "v13_league": {
            "search_calibrated": bool(cfg.search_calibrated),
            "ws_policy_anchor_active": ws_policy_anchor is not None,
            "w_anchor_policy_kl": float(cfg.w_anchor_policy_kl),
            "anchor_policy_temp": float(cfg.anchor_policy_temp),
            "w_entropy": float(cfg.w_entropy),
            "v13_mode": bool(cfg.v13_mode),
            "mixed_targets": bool(cfg.mixed_targets),
            "pass_mask_frac": float(cfg.pass_mask_frac),
            "cohort_oracle": bool(cfg.cohort_oracle),
            "w_rnad_kl": float(cfg.w_rnad_kl),
            "w_distill_end": float(cfg.w_distill_end),
            "human_zoo_active": collector.use_v13_human_zoo,
            "effective_fracs": [round(x, 4) for x in collector.effective_fracs],
            "human_1v3_games": collector.seat_layout.n_human_1v3,
            "human_2v2_games": collector.seat_layout.n_human_2v2,
            "expected_learner_frac": round(collector.seat_layout.expected_learner_frac, 4),
            "human_play_clones": collector.v13_human_zoo.num_play_clones if collector.v13_human_zoo is not None else 0,
            "human_neural_pass": collector.v13_human_zoo.has_neural_pass if collector.v13_human_zoo is not None else False,
            "pfsp_beta": cfg.pfsp_beta,
            "multistep_rnad_eta": cfg.multistep_rnad_eta,
            "value_target_mode": cfg.value_target_mode,
            "value_mc_blend": cfg.value_mc_blend,
            "trick_stratified_adv": cfg.trick_stratified_adv,
            "w_aux_hand_pts": cfg.w_aux_hand_pts,
            "w_aux_moon_brier": cfg.w_aux_moon_brier,
            "last_zoo_u": round(last_zoo_u, 4),
            "last_human_u": round(last_human_u, 4),
            "last_league_u": round(last_league_u, 4),
        },
        "wall_sec": round(wall_sec, 2),
        "rollout_sec": round(tot_rollout_sec, 2),
        "train_sec": round(tot_train_sec, 2),
        "dp_sec": round(tot_dp_sec, 2),
        "throughput": {
            "hands_per_sec": round(hands_ps, 1),
            "train_pos_per_sec": round(train_pps, 1),
            "cum_hands_per_sec": round(cum_hands_ps, 1),
            "cum_train_pos_per_sec": round(cum_train_pps, 1),
            "peak_vram_gb": round(vram_gb, 3),
            "peak_bf16_tflops": round(peak_bf16_cluster / 1e12, 1),
            "bf16_mfu_pct": round(mfu_bf16_pct, 2),
            "fp8_active": fp8_active,
            "peak_fp8_tflops": round(peak_fp8_cluster / 1e12, 1),
            "fp8_mfu_pct": round(mfu_fp8_pct, 2) if fp8_active else None,
            "mean_rollout_wait_ms": round(mean_wait_ms, 3) if cfg.async_rollout else None,
            "nan_steps": nan_count,
        },
        "profile": {
            "rollout_ms": prof_rollout_ms,
            "train_step_ms": prof_train_summary,
        },
        "playok_info": playok_info,
        "v10_baselines": v10_base,
        "eval_history": eval_history,
        "best_score": round(best_score, 6),
        "best_ckpt": str(out_dir / "best_v12.pt"),
        "latest_ckpt": str(out_dir / "latest_v12.pt"),
    }
    if is_main:
        (out_dir / "v12_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        if commit_fn is not None:
            commit_fn()

    cleanup_distributed()
    return summary


def dev_of(t: torch.Tensor) -> torch.device:
    return t.device


# ---------------------------------------------------------------------------
# 9. Parity & Zero-Leakage Self-Test (fast CPU/GPU check)
# ---------------------------------------------------------------------------


def run_parity_checks(device_str: str = "cpu") -> dict[str, Any]:
    """Verify (1) incremental tracker == extract_v4_teacher_inputs_from_state, (2) C<->D symmetry, (3) Implicit Sinkhorn grad parity."""
    from gpu_env import swap_cd_state_gpu

    dev = torch.device(device_str)
    torch.manual_seed(0)
    pre, pdir, scores = deal_hands_gpu(8, dev, rules_id=3, target_score=75)
    passes = heuristic_pass_gpu(pre, pdir)
    st = apply_passes_gpu(pre, pdir, passes, scores, rules_id=3, target_score=75)
    tracker = _IncrementalV4Tracker(8, dev)
    tb = _EnvTables.get(dev)

    max_diff_tracker = 0.0
    for ply in range(20):
        legal = legal_mask_gpu(st)
        d208, s106, tac24, _ = encode_play_obs_gpu(st, seat=None, legal_mask=legal, out_known=True, in_known=True)
        c_sp = s106[:, :52]
        dom_u8 = torch.where((c_sp >= 208) & (c_sp < 572), c_sp - tb.card_dom_base[None, :], 0).to(torch.uint8)
        fast_in = tracker.extract_step(st, legal, tac24, dom_u8)
        ref_in, _ = extract_v4_teacher_inputs_from_state(st, seat=None, legal_mask=legal, tactical_24=tac24)
        for f in dataclasses.fields(V4TeacherInputs):
            a = getattr(fast_in, f.name)
            b = getattr(ref_in, f.name)
            if a is None or b is None:
                assert a is None and b is None
                continue
            if not isinstance(a, torch.Tensor):
                assert a == b, f"field {f.name}: {a!r} != {b!r}"
                continue
            d = float((a.float() - b.float()).abs().max().item())
            max_diff_tracker = max(max_diff_tracker, d)
        act = legal.long().argmax(dim=1)
        tracker.record_play(st, act, ply)
        step_gpu(st, act)

    # Check C<->D symmetry parity at ply=20 (trick 5 >= 1)
    legal = legal_mask_gpu(st)
    _, s106, tac24, _ = encode_play_obs_gpu(st, seat=None, legal_mask=legal)
    in_orig, _ = extract_v4_teacher_inputs_from_state(st, seat=None, legal_mask=legal, tactical_24=tac24)
    st_sw = swap_cd_state_gpu(st)
    leg_sw = legal_mask_gpu(st_sw)
    _, _, tac_sw, _ = encode_play_obs_gpu(st_sw, seat=None, legal_mask=leg_sw)
    in_ref_sw, _ = extract_v4_teacher_inputs_from_state(st_sw, seat=None, legal_mask=leg_sw, tactical_24=tac_sw)

    in_fast_sw, _, _, _, _, _ = swap_cd_v4_inputs(in_orig, torch.ones((8,), device=dev, dtype=torch.bool))
    max_diff_cd = 0.0
    for f in dataclasses.fields(V4TeacherInputs):
        a = getattr(in_fast_sw, f.name)
        b = getattr(in_ref_sw, f.name)
        if a is None or b is None:
            continue
        if not isinstance(a, torch.Tensor):
            assert a == b, f"field {f.name}: {a!r} != {b!r}"
            continue
        d = float((a.float() - b.float()).abs().max().item())
        max_diff_cd = max(max_diff_cd, d)

    # Check Implicit-Diff Sinkhorn forward & gradient parity vs reference
    actor = st.current_actor
    my_h = st.hands[st.b_idx, actor]
    unseen = (~my_h) & (~st.played_bool)
    own = torch.where(unseen, (((st.card_owner_abs - actor[:, None].to(torch.int8)) & 3) - 1), -1).to(torch.int8)
    c_sp = s106[:, :52]
    dom = torch.where((c_sp >= 208) & (c_sp < 572), c_sp - tb.card_dom_base[None, :], 0).to(torch.uint8)
    l_ref = torch.randn(8, 156, device=dev, requires_grad=True)
    l_fast = l_ref.detach().clone().requires_grad_(True)
    loss_ref, info_ref = sinkhorn_belief_loss_gpu(l_ref, own, dom, qs_weight=3.0, brier_weight=1.0, diagnostics=False, return_marginals=True)
    g_ref, = torch.autograd.grad(loss_ref, l_ref)
    fast_sk = _FastImplicitSinkhornLoss(dev, compile_fn=False, qs_weight=3.0, brier_weight=1.0)
    loss_fast, p_fast, _ = fast_sk(l_fast, own, dom)
    g_fast, = torch.autograd.grad(loss_fast, l_fast)
    sk_loss_diff = abs(float(loss_ref.detach() - loss_fast.detach()))
    sk_marg_diff = float((p_fast.detach() - info_ref["marginals"].detach()).abs().max())
    sk_grad_diff = float((g_fast - g_ref).abs().max())

    assert max_diff_tracker < 1e-6, f"Incremental tracker parity failed: max_diff={max_diff_tracker}"
    assert max_diff_cd < 1e-6, f"C<->D symmetry parity failed: max_diff={max_diff_cd}"
    assert sk_loss_diff < 1e-6 and sk_marg_diff < 1e-6 and sk_grad_diff < 1e-4, (
        f"Implicit Sinkhorn parity failed: loss={sk_loss_diff} marg={sk_marg_diff} grad={sk_grad_diff}"
    )
    return {
        "tracker_max_diff": max_diff_tracker,
        "cd_sym_max_diff": max_diff_cd,
        "sinkhorn_loss_diff": sk_loss_diff,
        "sinkhorn_marg_diff": sk_marg_diff,
        "sinkhorn_grad_diff": sk_grad_diff,
        "ok": True,
    }


# ---------------------------------------------------------------------------
# 10. CLI Entrypoint (single-GPU & `torchrun` DDP compatible)
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="IronHeart v12/v13 Online GPU Self-Play + Human-Clone League Trainer")
    ap.add_argument("--arch", default="v4a", help="Architecture name (v4a, v4b, v4c, v4a_small, v4a_large, v4a_xl, v4a_512)")
    ap.add_argument("--d-model", type=int, default=0, help="Optional model width override (e.g. 384 for V4C D=384)")
    ap.add_argument("--n-heads", type=int, default=0, help="Optional attention head count override (e.g. 6 for D=384)")
    ap.add_argument("--arch-kwargs", default="{}", help="JSON dict of architecture overrides")
    ap.add_argument("--steps", "--total-steps", dest="steps", type=int, default=2000, help="Total optimizer update steps")
    ap.add_argument("--batch-games", type=int, default=2048, help="Concurrent hands per online rollout (per GPU)")
    ap.add_argument("--minibatch-size", type=int, default=4096, help="Transitions per optimizer step (per GPU)")
    ap.add_argument("--steps-per-rollout", type=int, default=24, help="Optimizer steps per fresh rollout")
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--lr-min", type=float, default=3e-5)
    ap.add_argument("--warmup-steps", type=int, default=50)
    ap.add_argument(
        "--auto-scale-lr",
        action="store_true",
        help="Auto-scale lr/warmup smoothly with global minibatch size (sqrt rule, capped at 2.5x vs 4096 baseline)",
    )
    ap.add_argument("--weight-decay", type=float, default=3e-2)
    ap.add_argument("--frac-self", type=float, default=0.25)
    ap.add_argument("--frac-league", type=float, default=0.15)
    ap.add_argument("--frac-human", type=float, default=0.45)
    ap.add_argument("--frac-heur", type=float, default=0.15)

    # v13 GPU Human-Clone League + Multi-Step R-NaD / TD(λ) Value flags
    ap.add_argument(
        "--v13-league",
        action="store_true",
        help=(
            "Enable recommended v13 GPU League preset (v13_mode, mixed_targets, cohort_oracle, "
            "pass_mask_frac=0.15, human_zoo_frac=0.30, pfsp=1.5, rnad_eta=0.05, w_rnad_kl=0.0, "
            "w_distill_end=0.0, td_lambda_mc, trick_adv, aux heads)"
        ),
    )
    ap.add_argument(
        "--search-calibrated",
        "--v14",
        dest="search_calibrated",
        action="store_true",
        help=(
            "Enable v14 Search-Calibrated preset: warm-start from shipped v12, keep a frozen "
            "policy-logit KL anchor (w_anchor_policy_kl=0.35), gentle PPO (w_ppo=0.25), "
            "w_distill 0.20->0.05, w_entropy=0.02, real_playok_frac=0.06, and free belief/utility "
            "training on the refreshed GM PlayOK corpus + mixed {75,100,150} diverse league"
        ),
    )
    ap.add_argument(
        "--v13-mode",
        action="store_true",
        help="Enable v13 Phase 0C-1 live detached base_u + 2*tanh residual, abs_gap, and V4C is_2c_active",
    )
    ap.add_argument(
        "--mixed-targets",
        action="store_true",
        help="Sample mixed match target_score in {75: 0.60, 100: 0.34, 150: 0.06} for online rollouts",
    )
    ap.add_argument(
        "--pass-mask-frac",
        type=float,
        default=None,
        help="Fraction of synthetic rollout hands masking pass visibility (out_known=False, in_known=False; 0.15 under --v13-league/--search-calibrated)",
    )
    ap.add_argument(
        "--cohort-oracle",
        action="store_true",
        help="Condition OracleCriticGPU on 8-dim opponent cohort / game-mode context (536-dim input)",
    )
    ap.add_argument("--human-zoo-frac", type=float, default=0.0, help="v13 GPU Human-Clone Zoo cohort fraction (e.g. 0.30)")
    ap.add_argument("--human-zoo-mixed-frac", type=float, default=0.30, help="Fraction of human-zoo games with 2v2 learner+human seats")
    ap.add_argument("--human-play-paths", default="", help="Comma-separated frozen HumanPlayNet .ihbn paths for multi-clone zoo")
    ap.add_argument("--human-pass-paths", default="", help="Comma-separated frozen neural HumanPassNet .ihbn paths")
    ap.add_argument("--human-neural-pass-frac", type=float, default=0.25)
    ap.add_argument("--human-aggression-frac", type=float, default=0.25)
    ap.add_argument("--human-aggression-scale", type=float, default=0.45)
    ap.add_argument("--human-heur-frac", type=float, default=0.12)
    ap.add_argument("--pfsp-beta", type=float, default=0.0, help="PFSP priority exponent over league snapshots (0=uniform, e.g. 1.5)")
    ap.add_argument("--multistep-rnad-eta", type=float, default=0.0, help="Trajectory-level multi-step R-NaD eta (e.g. 0.05)")
    ap.add_argument("--rnad-log-ratio-clip", type=float, default=4.0)
    ap.add_argument("--value-target-mode", default="mc", choices=("mc", "td_lambda", "td_lambda_mc"))
    ap.add_argument("--value-mc-blend", type=float, default=0.50)
    ap.add_argument("--trick-stratified-adv", action="store_true", help="Normalize advantages per trick phase (0..3/4..7/8..11)")
    ap.add_argument("--w-aux-hand-pts", type=float, default=0.0, help="AuxHandValueHeads exact raw & moon-adjusted hand points weight")
    ap.add_argument("--w-aux-moon-brier", type=float, default=0.0, help="Calibrated 5-class moon probability Brier + focal CE weight")
    ap.add_argument("--aux-hidden-dim", type=int, default=128)

    ap.add_argument("--dropout", type=float, default=0.08)
    ap.add_argument("--belief-logit-l2", type=float, default=1e-4)
    ap.add_argument("--w-ppo", type=float, default=None, help="PPO surrogate weight (default 0.25 under --search-calibrated, else 0.50)")
    ap.add_argument("--moon-threat-weight", type=float, default=2.0)
    ap.add_argument("--w-rnad-kl", type=float, default=None, help="Explicit KL magnet weight (defaults to 0.0 when multistep R-NaD is active, else 0.10)")
    ap.add_argument("--ema-magnet-decay", type=float, default=0.995)
    ap.add_argument("--w-distill-start", type=float, default=None, help="Initial v10 teacher distillation weight (default 0.20 under --search-calibrated, else 0.50)")
    ap.add_argument("--w-distill-end", type=float, default=None, help="Final teacher distillation weight (default 0.05 under --search-calibrated, 0.0 under --v13-league, else 0.05)")
    ap.add_argument("--w-anchor-policy-kl", type=float, default=None, help="Frozen warm-start policy-logit KL anchor weight (default 0.35 under --search-calibrated, else 0.0)")
    ap.add_argument("--anchor-policy-temp", type=float, default=1.0, help="Temperature for frozen warm-start policy-logit KL anchor")
    ap.add_argument("--w-entropy", type=float, default=None, help="Policy entropy bonus (default 0.020 under --search-calibrated, else 0.015)")
    ap.add_argument("--exact-dp-every", type=int, default=64)
    ap.add_argument("--exact-dp-rows", type=int, default=32)
    ap.add_argument("--real-playok-frac", type=float, default=None, help="Fraction of minibatch from real PlayOK train hands (default 0.06 under --search-calibrated, else 0.01)")
    ap.add_argument("--playok-jsonl", default="", help="Path to PlayOK live_hands_all.jsonl (locked val source)")
    ap.add_argument("--human-train-jsonl", default="", help="Explicit pre-split human train JSONL (e.g. human_hands_train.jsonl)")
    ap.add_argument("--locked-val-uids-json", default="", help="Optional locked_playok_val_uids.json for zero-overlap assertion")
    ap.add_argument("--self-play-pass-ckpt", default="", help="Optional pass IHBN for self-play tables (e.g. /vol/v12/pass_v12_compat.ihbn)")
    ap.add_argument("--human-play-path", default="", help="Path to human_meta_play_v3.ihbn (or v2)")
    ap.add_argument("--human-bundle-path", default="", help="Path to human_play_v4_bundle.pt")
    ap.add_argument("--models-dir", default=str(REPO_ROOT / "models"))
    ap.add_argument("--core-dir", default=str(REPO_ROOT / "src" / "core"))
    ap.add_argument("--out-dir", default="ml/checkpoints/v12_online")
    ap.add_argument("--resume", default="auto")
    ap.add_argument("--warm-start-ckpt", default="", help="Warm-start model weights from prior checkpoint (resetting step/optimizer)")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument("--ckpt-every", type=int, default=100)
    ap.add_argument("--log-every", type=int, default=20)
    ap.add_argument("--max-wall-minutes", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--no-bf16", action="store_true")
    ap.add_argument("--fp8-linear", action="store_true", help="Enable torchao dynamic FP8 strictly on large Transformer block Linear layers")
    ap.add_argument(
        "--fp8-recipe",
        default="rowwise",
        choices=("rowwise", "tensorwise", "mxfp8"),
        help="torchao Float8LinearConfig recipe when --fp8-linear is set (default: rowwise)",
    )
    ap.add_argument(
        "--async-rollout",
        action="store_true",
        help="Overlap next online rollout on a dedicated CUDA stream with current training steps (1-rollout off-policy lag)",
    )
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--no-compile-env", action="store_true")
    ap.add_argument("--no-cd-aug", "--no-cd-sym", dest="no_cd_aug", action="store_true")
    ap.add_argument("--no-oracle", action="store_true")
    ap.add_argument("--no-profile", action="store_true", help="Disable steady-state CUDA event profiler")
    ap.add_argument("--self-test", action="store_true", help="Run fast parity checks & exit")
    return ap.parse_args(argv)


def build_v12_config_from_args(args: argparse.Namespace) -> V12Config:
    arch_kw = json.loads(args.arch_kwargs)
    if args.d_model > 0:
        arch_kw["d_model"] = int(args.d_model)
    if args.n_heads > 0:
        arch_kw["n_heads"] = int(args.n_heads)

    # Apply --v13-league / --search-calibrated (v14) preset defaults without overriding explicit user CLI flags
    sc_mode = bool(getattr(args, "search_calibrated", False))
    league_preset = bool(args.v13_league or sc_mode)
    v13_mode = bool(args.v13_mode or league_preset)
    mixed_targets = bool(args.mixed_targets or league_preset)
    cohort_oracle = bool(args.cohort_oracle or league_preset)
    pass_mask_frac = (
        float(args.pass_mask_frac)
        if args.pass_mask_frac is not None
        else (0.15 if league_preset else 0.0)
    )
    human_zoo_frac = args.human_zoo_frac if args.human_zoo_frac > 0.0 else (0.30 if league_preset else 0.0)
    pfsp_beta = args.pfsp_beta if args.pfsp_beta > 0.0 else (1.5 if league_preset else 0.0)
    multistep_rnad_eta = args.multistep_rnad_eta if args.multistep_rnad_eta > 0.0 else (0.05 if league_preset else 0.0)
    value_target_mode = (
        args.value_target_mode
        if args.value_target_mode != "mc"
        else ("td_lambda_mc" if league_preset else "mc")
    )
    trick_stratified_adv = bool(args.trick_stratified_adv or league_preset)
    w_aux_hand_pts = args.w_aux_hand_pts if args.w_aux_hand_pts > 0.0 else (0.50 if league_preset else 0.0)
    w_aux_moon_brier = args.w_aux_moon_brier if args.w_aux_moon_brier > 0.0 else (0.35 if league_preset else 0.0)
    # Phase 0C-1 P1: eliminate double R-NaD (disable explicit w_rnad_kl when trajectory-level multistep R-NaD is active)
    if args.w_rnad_kl is not None:
        w_rnad_kl = float(args.w_rnad_kl)
    else:
        w_rnad_kl = 0.0 if (league_preset and multistep_rnad_eta > 0.0) else 0.10
    if args.w_ppo is not None:
        w_ppo = float(args.w_ppo)
    else:
        w_ppo = 0.25 if sc_mode else 0.50
    if args.w_distill_start is not None:
        w_distill_start = float(args.w_distill_start)
    else:
        w_distill_start = 0.20 if sc_mode else 0.50
    if args.w_distill_end is not None:
        w_distill_end = float(args.w_distill_end)
    else:
        w_distill_end = 0.05 if sc_mode else (0.0 if args.v13_league else 0.05)
    if args.w_anchor_policy_kl is not None:
        w_anchor_policy_kl = float(args.w_anchor_policy_kl)
    else:
        w_anchor_policy_kl = 0.35 if sc_mode else 0.0
    if args.w_entropy is not None:
        w_entropy = float(args.w_entropy)
    else:
        w_entropy = 0.020 if sc_mode else 0.015
    if args.real_playok_frac is not None:
        real_playok_frac = float(args.real_playok_frac)
    else:
        real_playok_frac = 0.06 if sc_mode else 0.01

    return V12Config(
        arch=args.arch,
        arch_kwargs=arch_kw,
        bf16=not args.no_bf16,
        fp8_linear=args.fp8_linear,
        fp8_recipe=args.fp8_recipe,
        async_rollout=args.async_rollout,
        auto_scale_lr=args.auto_scale_lr,
        compile_train=not args.no_compile,
        compile_env=not (args.no_compile or args.no_compile_env),
        total_steps=args.steps,
        batch_games=args.batch_games,
        minibatch_size=args.minibatch_size,
        steps_per_rollout=args.steps_per_rollout,
        lr=args.lr,
        lr_min=args.lr_min,
        warmup_steps=args.warmup_steps,
        weight_decay=args.weight_decay,
        frac_self=args.frac_self,
        frac_league=args.frac_league,
        frac_human=args.frac_human,
        frac_heur=args.frac_heur,
        v13_mode=v13_mode,
        mixed_targets=mixed_targets,
        pass_mask_frac=pass_mask_frac,
        cohort_oracle=cohort_oracle,
        human_zoo_frac=human_zoo_frac,
        human_zoo_mixed_frac=args.human_zoo_mixed_frac,
        human_play_paths=args.human_play_paths,
        human_pass_paths=args.human_pass_paths,
        human_neural_pass_frac=args.human_neural_pass_frac,
        human_aggression_frac=args.human_aggression_frac,
        human_aggression_scale=args.human_aggression_scale,
        human_heur_frac=args.human_heur_frac,
        pfsp_beta=pfsp_beta,
        multistep_rnad_eta=multistep_rnad_eta,
        rnad_log_ratio_clip=args.rnad_log_ratio_clip,
        value_target_mode=value_target_mode,
        value_mc_blend=args.value_mc_blend,
        trick_stratified_adv=trick_stratified_adv,
        w_aux_hand_pts=w_aux_hand_pts,
        w_aux_moon_brier=w_aux_moon_brier,
        aux_hidden_dim=args.aux_hidden_dim,
        dropout=args.dropout,
        belief_logit_l2=args.belief_logit_l2,
        w_ppo=w_ppo,
        moon_threat_weight=args.moon_threat_weight,
        w_rnad_kl=w_rnad_kl,
        ema_magnet_decay=args.ema_magnet_decay,
        w_distill_start=w_distill_start,
        w_distill_end=w_distill_end,
        w_anchor_policy_kl=w_anchor_policy_kl,
        anchor_policy_temp=float(args.anchor_policy_temp),
        search_calibrated=sc_mode,
        w_entropy=w_entropy,
        exact_dp_every=args.exact_dp_every,
        exact_dp_rows=args.exact_dp_rows,
        real_playok_frac=real_playok_frac,
        playok_jsonl=args.playok_jsonl,
        human_train_jsonl=args.human_train_jsonl,
        locked_val_uids_json=args.locked_val_uids_json,
        self_play_pass_ckpt=args.self_play_pass_ckpt,
        human_play_path=args.human_play_path,
        human_bundle_path=args.human_bundle_path,
        models_dir=args.models_dir,
        core_dir=args.core_dir,
        out_dir=args.out_dir,
        resume=args.resume,
        warm_start_ckpt=args.warm_start_ckpt,
        eval_every=args.eval_every,
        ckpt_every=args.ckpt_every,
        log_every=args.log_every,
        profile_steady=not args.no_profile,
        max_wall_minutes=args.max_wall_minutes,
        seed=args.seed,
        cd_symmetry_aug=not args.no_cd_aug,
        use_oracle_critic=not args.no_oracle,
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        res = run_parity_checks("cpu")
        print(json.dumps(res, indent=2))
        return 0

    cfg = build_v12_config_from_args(args)
    summary = run_v12_online_training(cfg)
    if int(os.environ.get("RANK", "0")) == 0:
        print(json.dumps(summary, indent=2, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
