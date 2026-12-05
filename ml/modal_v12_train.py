"""IronHeart v12 Online GPU Self-Play + Human-Meta Zoo Modal H100 / H200 / B200 Launcher.

Wraps:
  - `ml/v12_online_train.py` (single-GPU H100/H200/B200 or multi-GPU `torchrun` DDP up to 8xH200 / 8xB200)
  - `ml/export_v4_ihbn.py` (V4 Teacher -> IHBN v3 drop-in + IHBN v4 Student distillation & export)

Modal 1.x zero-rebuild caching:
  - All `apt_install` / `pip_install` / `env` steps precede `add_local_*` so edits to `ml/*.py`
    mount at container start with ZERO image rebuild.
  - Hopper (`H100`/`H200`) keeps `torch==2.6.0` + `/vol/.cache/{inductor,triton}` untouched.
  - Blackwell (`B200`/`B100`/`GB200`, `sm_100`) uses a dedicated `cu128` (`torch>=2.7.1`, `torchao`)
    image with isolated `/vol/.cache/{inductor,triton}_cu128` caches.

Examples (run from repo root on a machine with Modal configured):
  # 1. Fast H100 smoke & throughput benchmark (~1.5-2.5 min):
  uvx --from modal modal run ml/modal_v12_train.py \\
      --arch v4a --steps 150 --batch-games 2048 --minibatch-size 4096 \\
      --steps-per-rollout 24 --exact-dp-every 32 --eval-every 150 \\
      --run-name v12_opt_bench_v1 --resume never

  # 2. Single-B200 smoke & FP8 benchmark (Blackwell sm_100 cu128 image):
  uvx --from modal modal run ml/modal_v12_train.py \\
      --gpu B200 --arch v4c --d-model 384 --n-heads 6 --steps 150 \\
      --batch-games 4096 --minibatch-size 8192 --steps-per-rollout 24 \\
      --fp8-linear --eval-every 150 --run-name v12_b200_smoke --resume never

  # 3. Multi-GPU 8xH200 DDP training run:
  uvx --from modal modal run ml/modal_v12_train.py \\
      --gpu H200:8 --arch v4c --d-model 384 --n-heads 6 --steps 6000 \\
      --batch-games 4096 --minibatch-size 8192 --steps-per-rollout 24 \\
      --auto-scale-lr --eval-every 200 --run-name v12_h200x8_v4c384

  # 4. Multi-GPU 8xB200 DDP flagship training run:
  uvx --from modal modal run ml/modal_v12_train.py \\
      --gpu B200:8 --arch v4c --d-model 512 --n-heads 8 --steps 8000 \\
      --batch-games 4096 --minibatch-size 8192 --steps-per-rollout 24 \\
      --auto-scale-lr --fp8-linear --eval-every 200 --run-name v12_b200x8_v4c512

  # 5. Standalone distillation & export from an existing checkpoint on `/vol`:
  uvx --from modal modal run ml/modal_v12_train.py \\
      --export-only --teacher-ckpt /vol/runs/v12_b200x8_v4c512/best_v12.pt \\
      --run-name v12_b200x8_v4c512 --export-mode both --export-steps 500
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from pathlib import Path
from typing import Any

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_LOCAL = REPO_ROOT / "models"

app = modal.App("ironheart-v12-online")
vol = modal.Volume.from_name("ironheart-v7-gpu", create_if_missing=True)

_LOCAL_ML_IGNORE = [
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
]


def _attach_local_code_and_assets(base_img: modal.Image) -> modal.Image:
    """Mount local `ml/`, utility tables, and `models/` at container start (zero image rebuild)."""
    img = (
        base_img.add_local_dir(
            str(REPO_ROOT / "ml"),
            remote_path="/app/ml",
            ignore=_LOCAL_ML_IGNORE,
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
    if MODELS_LOCAL.is_dir():
        img = img.add_local_dir(
            str(MODELS_LOCAL),
            remote_path="/app/models",
            ignore=["*.pt", "*.tmp", ".DS_Store"],
        )
    return img


# Hopper (H100 / H200) image — preserved byte-for-byte in build layers for zero cache churn.
_hopper_base = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("build-essential")
    .pip_install("torch==2.6.0", "numpy==2.2.3")
    .env(
        {
            "TORCHINDUCTOR_CACHE_DIR": "/vol/.cache/inductor",
            "TRITON_CACHE_DIR": "/vol/.cache/triton",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "PYTHONUNBUFFERED": "1",
            "NCCL_ASYNC_ERROR_HANDLING": "1",
        }
    )
)
image = _attach_local_code_and_assets(_hopper_base)

# Blackwell (B200 / B100 / GB200, sm_100) image — CUDA 12.8 PyTorch + torchao + isolated caches.
_blackwell_base = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("build-essential")
    .pip_install(
        "torch>=2.7.1",
        index_url="https://download.pytorch.org/whl/cu128",
    )
    .pip_install(
        "numpy==2.2.3",
        "torchao",
        extra_index_url="https://download.pytorch.org/whl/cu128",
    )
    .env(
        {
            "TORCHINDUCTOR_CACHE_DIR": "/vol/.cache/inductor_cu128",
            "TRITON_CACHE_DIR": "/vol/.cache/triton_cu128",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "PYTHONUNBUFFERED": "1",
            "NCCL_ASYNC_ERROR_HANDLING": "1",
        }
    )
)
image_blackwell = _attach_local_code_and_assets(_blackwell_base)


def _normalize_gpu_spec(gpu: str) -> str:
    """Normalize GPU spec string (e.g. 'b200:8' -> 'B200:8', 'h200' -> 'H200')."""
    raw = (gpu or "H100").strip()
    if not raw:
        return "H100"
    if ":" in raw:
        family, count = raw.split(":", 1)
        return f"{family.strip().upper()}:{count.strip()}"
    return raw.upper()


def _parse_gpu_count(gpu: str) -> int:
    norm = _normalize_gpu_spec(gpu)
    if ":" not in norm:
        return 1
    try:
        return max(1, int(norm.split(":", 1)[1]))
    except ValueError:
        return 1


def _is_blackwell_gpu(gpu: str) -> bool:
    """Return True for Blackwell-family GPU specs requiring CUDA 12.8 / sm_100 PyTorch."""
    family = _normalize_gpu_spec(gpu).split(":", 1)[0]
    return family.startswith(("B200", "B100", "GB200"))


def _resolve_modal_target(gpu: str) -> tuple[str, str, int, bool, float]:
    """Resolve normalized GPU spec -> (entrypoint_name, modal_gpu_spec, nproc, is_blackwell, default_wall_min).

    Pure helper used by `main()` and unit tests to guarantee Blackwell specs NEVER route to
    the Hopper `torch==2.6.0` image.
    """
    norm = _normalize_gpu_spec(gpu)
    nproc = _parse_gpu_count(norm)
    is_bw = _is_blackwell_gpu(norm)
    if nproc == 1:
        if is_bw:
            return ("run_v12_single_b200", norm, 1, True, 105.0)
        return ("run_v12_single", norm, 1, False, 105.0)
    if is_bw:
        return ("run_v12_ddp_b200_8", norm, nproc, True, 335.0)
    if norm == "H200:8" or nproc >= 8:
        return ("run_v12_ddp_h200_8", norm, nproc, False, 220.0)
    return ("run_v12_ddp", norm, nproc, False, 155.0)


def _ensure_compiler_cache_dirs() -> None:
    inductor_dir = os.environ.get("TORCHINDUCTOR_CACHE_DIR", "/vol/.cache/inductor")
    triton_dir = os.environ.get("TRITON_CACHE_DIR", "/vol/.cache/triton")
    os.makedirs(inductor_dir, exist_ok=True)
    os.makedirs(triton_dir, exist_ok=True)


def _preflight_and_resolve_vol_assets(
    playok_jsonl: str,
    human_train_jsonl: str,
    locked_val_uids_json: str,
    self_play_pass_ckpt: str,
    human_play_path: str,
    human_bundle_path: str,
) -> tuple[str, str, str, str, str, str]:
    """Verify mounted `/app` assets and resolve standard `/vol` zero-leakage data/opponent paths."""
    for fname in ("utility_table.bin", "utility_table_pairwise.bin", "utility_table_shared_first.bin"):
        p = Path("/app/src/core") / fname
        if not p.is_file() or p.stat().st_size != 107_520:
            raise RuntimeError(
                f"Missing or corrupt utility table at {p} "
                f"(exists={p.exists()}, size={p.stat().st_size if p.exists() else 0})"
            )
    for fname in ("play.ihbn", "pass.ihbn", "belief.ihbn"):
        p = Path("/app/models") / fname
        if not p.is_file():
            raise FileNotFoundError(f"Missing baseline IHBN model: {p}")

    resolved_jsonl = playok_jsonl
    if not resolved_jsonl:
        for cand in (
            "/vol/data/live_hands_all.jsonl",
            "/vol/data/playok_clean.jsonl",
        ):
            if Path(cand).is_file():
                resolved_jsonl = cand
                break

    resolved_human_train = human_train_jsonl
    if not resolved_human_train:
        for cand in ("/vol/data/human_hands_train.jsonl",):
            if Path(cand).is_file():
                resolved_human_train = cand
                break

    resolved_locked_val = locked_val_uids_json
    if not resolved_locked_val:
        for cand in ("/vol/data/locked_playok_val_uids.json",):
            if Path(cand).is_file():
                resolved_locked_val = cand
                break

    resolved_self_pass = self_play_pass_ckpt
    if not resolved_self_pass:
        for cand in ("/vol/v12/pass_v12_compat.ihbn",):
            if Path(cand).is_file():
                resolved_self_pass = cand
                break

    resolved_human_play = human_play_path
    if not resolved_human_play:
        for cand in (
            "/vol/data/human_meta_play_gm1700.ihbn",
            "/vol/data/human_meta_play_v3.ihbn",
            "/vol/data/human_meta_play_v2.ihbn",
            "/vol/runs/v11_human_meta_r2/human_meta_play/human_meta_play.ihbn",
            "/vol/runs/v11_human_meta/human_meta_play/human_meta_play.ihbn",
        ):
            if Path(cand).is_file():
                resolved_human_play = cand
                break

    resolved_bundle = human_bundle_path
    if not resolved_bundle:
        for cand in (
            "/vol/data/human_play_gm1700_bundle.pt",
            "/vol/data/human_play_v4_bundle.pt",
            "/vol/data/playok_human_meta.pt",
        ):
            if Path(cand).is_file():
                resolved_bundle = cand
                break

    runtime_info = ""
    try:
        import torch

        gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
        gpu_cnt = torch.cuda.device_count() if torch.cuda.is_available() else 0
        runtime_info = f" | torch={torch.__version__} cuda={torch.version.cuda} gpus={gpu_cnt}x{gpu_name}"
    except Exception:
        pass

    print(
        f"[modal_v12] preflight OK{runtime_info} | "
        f"playok_jsonl={resolved_jsonl or 'NONE'} | "
        f"human_train={resolved_human_train or 'NONE'} | locked_val={resolved_locked_val or 'NONE'} | "
        f"self_pass={resolved_self_pass or '/app/models/pass.ihbn'} | "
        f"human_play={resolved_human_play or 'NONE'} | human_bundle={resolved_bundle or 'NONE'}",
        flush=True,
    )
    return (
        resolved_jsonl,
        resolved_human_train,
        resolved_locked_val,
        resolved_self_pass,
        resolved_human_play,
        resolved_bundle,
    )


def _discover_elo_zoo_play_paths() -> str:
    """Auto-discover published 3-clone Elo zoo IHBNs on /vol/data when present."""
    cands = (
        "/vol/data/human_meta_play_elo1300_1550.ihbn",
        "/vol/data/human_meta_play_elo1600_1799.ihbn",
        "/vol/data/human_meta_play_elo1800p.ihbn",
    )
    found = [p for p in cands if Path(p).is_file()]
    return ",".join(found) if len(found) >= 2 else ""


def _discover_v14_diverse_play_paths() -> str:
    """Auto-discover diverse PlayOK GM + Elite + Elo Zoo + shipped GM play clones for v14 training."""
    cands = (
        "/vol/data/human_meta_play_gm1850.ihbn",
        "/vol/data/human_meta_play_gm1700.ihbn",
        "/vol/data/human_meta_play_elo1800p.ihbn",
        "/vol/data/human_meta_play_elo1600_1799.ihbn",
        "/vol/data/human_meta_play_elo1300_1550.ihbn",
        "/app/models/play.ihbn",
    )
    found = [p for p in cands if Path(p).is_file()]
    return ",".join(found) if len(found) >= 2 else ""


def _resolve_v13_league_params(
    *,
    v13_league: bool,
    search_calibrated: bool = False,
    human_zoo_frac: float,
    human_zoo_mixed_frac: float,
    human_play_paths: str,
    human_pass_paths: str,
    pfsp_beta: float,
    multistep_rnad_eta: float,
    value_target_mode: str,
    value_mc_blend: float,
    trick_stratified_adv: bool,
    w_aux_hand_pts: float,
    w_aux_moon_brier: float,
    v13_mode: bool = False,
    mixed_targets: bool = False,
    pass_mask_frac: float | None = None,
    cohort_oracle: bool = False,
    w_rnad_kl: float | None = None,
    w_distill_start: float | None = None,
    w_distill_end: float | None = None,
    w_ppo: float | None = None,
    w_entropy: float | None = None,
    real_playok_frac: float | None = None,
    w_anchor_policy_kl: float | None = None,
    anchor_policy_temp: float = 1.0,
) -> dict[str, Any]:
    """Apply `--v13-league` / `--search-calibrated` (v14) preset defaults cleanly without overriding explicit flags."""
    preset = bool(v13_league or search_calibrated)
    eff_rnad_eta = multistep_rnad_eta if multistep_rnad_eta > 0.0 else (0.05 if preset else 0.0)
    if w_rnad_kl is not None:
        eff_w_rnad_kl = float(w_rnad_kl)
    else:
        eff_w_rnad_kl = 0.0 if (preset and eff_rnad_eta > 0.0) else 0.10
    if w_distill_start is not None:
        eff_w_distill_start = float(w_distill_start)
    else:
        eff_w_distill_start = 0.20 if search_calibrated else 0.50
    if w_distill_end is not None:
        eff_w_distill_end = float(w_distill_end)
    else:
        eff_w_distill_end = 0.05 if search_calibrated else (0.0 if v13_league else 0.05)
    if w_ppo is not None:
        eff_w_ppo = float(w_ppo)
    else:
        eff_w_ppo = 0.25 if search_calibrated else 0.50
    if w_entropy is not None:
        eff_w_entropy = float(w_entropy)
    else:
        eff_w_entropy = 0.020 if search_calibrated else 0.015
    if real_playok_frac is not None:
        eff_real_playok = float(real_playok_frac)
    else:
        eff_real_playok = 0.06 if search_calibrated else 0.01
    if w_anchor_policy_kl is not None:
        eff_w_anchor = float(w_anchor_policy_kl)
    else:
        eff_w_anchor = 0.35 if search_calibrated else 0.0
    eff_pass_mask_frac = (
        float(pass_mask_frac)
        if pass_mask_frac is not None
        else (0.15 if preset else 0.0)
    )
    return {
        "search_calibrated": bool(search_calibrated),
        "v13_mode": bool(v13_mode or preset),
        "mixed_targets": bool(mixed_targets or preset),
        "pass_mask_frac": eff_pass_mask_frac,
        "cohort_oracle": bool(cohort_oracle or preset),
        "human_zoo_frac": human_zoo_frac if human_zoo_frac > 0.0 else (0.30 if preset else 0.0),
        "human_zoo_mixed_frac": float(human_zoo_mixed_frac),
        "human_play_paths": human_play_paths,
        "human_pass_paths": human_pass_paths,
        "pfsp_beta": pfsp_beta if pfsp_beta > 0.0 else (1.5 if preset else 0.0),
        "multistep_rnad_eta": eff_rnad_eta,
        "value_target_mode": (
            value_target_mode
            if value_target_mode != "mc"
            else ("td_lambda_mc" if preset else "mc")
        ),
        "value_mc_blend": float(value_mc_blend),
        "trick_stratified_adv": bool(trick_stratified_adv or preset),
        "w_aux_hand_pts": w_aux_hand_pts if w_aux_hand_pts > 0.0 else (0.50 if preset else 0.0),
        "w_aux_moon_brier": w_aux_moon_brier if w_aux_moon_brier > 0.0 else (0.35 if preset else 0.0),
        "w_rnad_kl": eff_w_rnad_kl,
        "w_distill_start": eff_w_distill_start,
        "w_distill_end": eff_w_distill_end,
        "w_ppo": eff_w_ppo,
        "w_entropy": eff_w_entropy,
        "real_playok_frac": eff_real_playok,
        "w_anchor_policy_kl": eff_w_anchor,
        "anchor_policy_temp": float(anchor_policy_temp),
    }


def _run_v12_single_impl(
    *,
    arch: str = "v4a",
    d_model: int = 0,
    n_heads: int = 0,
    run_name: str = "v12_online_v4a",
    total_steps: int = 2000,
    batch_games: int = 2048,
    minibatch_size: int = 4096,
    steps_per_rollout: int = 24,
    lr: float = 4e-4,
    lr_min: float = 3e-5,
    warmup_steps: int = 50,
    auto_scale_lr: bool = False,
    weight_decay: float = 3e-2,
    frac_self: float = 0.25,
    frac_league: float = 0.15,
    frac_human: float = 0.45,
    frac_heur: float = 0.15,
    v13_league: bool = False,
    search_calibrated: bool = False,
    v13_mode: bool = False,
    mixed_targets: bool = False,
    pass_mask_frac: float | None = None,
    cohort_oracle: bool = False,
    human_zoo_frac: float = 0.0,
    human_zoo_mixed_frac: float = 0.30,
    human_play_paths: str = "",
    human_pass_paths: str = "",
    pfsp_beta: float = 0.0,
    multistep_rnad_eta: float = 0.0,
    value_target_mode: str = "mc",
    value_mc_blend: float = 0.50,
    trick_stratified_adv: bool = False,
    w_aux_hand_pts: float = 0.0,
    w_aux_moon_brier: float = 0.0,
    dropout: float = 0.08,
    belief_logit_l2: float = 1e-4,
    real_playok_frac: float | None = None,
    w_ppo: float | None = None,
    w_entropy: float | None = None,
    w_anchor_policy_kl: float | None = None,
    anchor_policy_temp: float = 1.0,
    moon_threat_weight: float = 2.0,
    w_rnad_kl: float | None = None,
    w_distill_start: float | None = None,
    w_distill_end: float | None = None,
    exact_dp_every: int = 64,
    exact_dp_rows: int = 32,
    eval_every: int = 100,
    ckpt_every: int = 200,
    log_every: int = 25,
    compile_train: bool = True,
    compile_env: bool = True,
    fp8_linear: bool = False,
    fp8_recipe: str = "rowwise",
    async_rollout: bool = False,
    cd_symmetry_aug: bool = True,
    profile_steady: bool = True,
    resume: str = "auto",
    warm_start_ckpt: str = "",
    max_wall_minutes: float = 105.0,
    default_wall_minutes: float = 105.0,
    playok_jsonl: str = "",
    human_train_jsonl: str = "",
    locked_val_uids_json: str = "",
    self_play_pass_ckpt: str = "",
    human_play_path: str = "",
    human_bundle_path: str = "",
    export_mode: str = "none",
    export_steps: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    vol.reload()
    _ensure_compiler_cache_dirs()
    sys.path.insert(0, "/app/ml")

    (
        resolved_jsonl,
        resolved_human_train,
        resolved_locked_val,
        resolved_self_pass,
        resolved_human_play,
        resolved_bundle,
    ) = _preflight_and_resolve_vol_assets(
        playok_jsonl,
        human_train_jsonl,
        locked_val_uids_json,
        self_play_pass_ckpt,
        human_play_path,
        human_bundle_path,
    )

    from v12_online_train import V12Config, run_v12_online_training

    arch_kwargs: dict[str, Any] = {}
    if d_model > 0:
        arch_kwargs["d_model"] = int(d_model)
    if n_heads > 0:
        arch_kwargs["n_heads"] = int(n_heads)

    eff_human_play_paths = human_play_paths
    if not eff_human_play_paths:
        if search_calibrated:
            eff_human_play_paths = _discover_v14_diverse_play_paths()
        elif v13_league:
            eff_human_play_paths = _discover_elo_zoo_play_paths()
    v13_kw = _resolve_v13_league_params(
        v13_league=v13_league,
        search_calibrated=search_calibrated,
        v13_mode=v13_mode,
        mixed_targets=mixed_targets,
        pass_mask_frac=pass_mask_frac,
        cohort_oracle=cohort_oracle,
        human_zoo_frac=human_zoo_frac,
        human_zoo_mixed_frac=human_zoo_mixed_frac,
        human_play_paths=eff_human_play_paths,
        human_pass_paths=human_pass_paths,
        pfsp_beta=pfsp_beta,
        multistep_rnad_eta=multistep_rnad_eta,
        value_target_mode=value_target_mode,
        value_mc_blend=value_mc_blend,
        trick_stratified_adv=trick_stratified_adv,
        w_aux_hand_pts=w_aux_hand_pts,
        w_aux_moon_brier=w_aux_moon_brier,
        w_rnad_kl=w_rnad_kl,
        w_distill_start=w_distill_start,
        w_distill_end=w_distill_end,
        w_ppo=w_ppo,
        w_entropy=w_entropy,
        real_playok_frac=real_playok_frac,
        w_anchor_policy_kl=w_anchor_policy_kl,
        anchor_policy_temp=anchor_policy_temp,
    )

    eff_wall_min = max_wall_minutes if max_wall_minutes > 0.0 else default_wall_minutes
    out_dir = f"/vol/runs/{run_name}"
    cfg = V12Config(
        arch=arch,
        arch_kwargs=arch_kwargs,
        fp8_linear=fp8_linear,
        fp8_recipe=fp8_recipe,
        async_rollout=async_rollout,
        auto_scale_lr=auto_scale_lr,
        compile_train=compile_train,
        compile_env=compile_env,
        total_steps=total_steps,
        batch_games=batch_games,
        minibatch_size=minibatch_size,
        steps_per_rollout=steps_per_rollout,
        lr=lr,
        lr_min=lr_min,
        warmup_steps=warmup_steps,
        weight_decay=weight_decay,
        frac_self=frac_self,
        frac_league=frac_league,
        frac_human=frac_human,
        frac_heur=frac_heur,
        search_calibrated=v13_kw["search_calibrated"],
        v13_mode=v13_kw["v13_mode"],
        mixed_targets=v13_kw["mixed_targets"],
        pass_mask_frac=v13_kw["pass_mask_frac"],
        cohort_oracle=v13_kw["cohort_oracle"],
        human_zoo_frac=v13_kw["human_zoo_frac"],
        human_zoo_mixed_frac=v13_kw["human_zoo_mixed_frac"],
        human_play_paths=v13_kw["human_play_paths"],
        human_pass_paths=v13_kw["human_pass_paths"],
        pfsp_beta=v13_kw["pfsp_beta"],
        multistep_rnad_eta=v13_kw["multistep_rnad_eta"],
        value_target_mode=v13_kw["value_target_mode"],
        value_mc_blend=v13_kw["value_mc_blend"],
        trick_stratified_adv=v13_kw["trick_stratified_adv"],
        w_aux_hand_pts=v13_kw["w_aux_hand_pts"],
        w_aux_moon_brier=v13_kw["w_aux_moon_brier"],
        dropout=dropout,
        belief_logit_l2=belief_logit_l2,
        real_playok_frac=v13_kw["real_playok_frac"],
        w_ppo=v13_kw["w_ppo"],
        w_entropy=v13_kw["w_entropy"],
        w_anchor_policy_kl=v13_kw["w_anchor_policy_kl"],
        anchor_policy_temp=v13_kw["anchor_policy_temp"],
        moon_threat_weight=moon_threat_weight,
        w_rnad_kl=v13_kw["w_rnad_kl"],
        w_distill_start=v13_kw["w_distill_start"],
        w_distill_end=v13_kw["w_distill_end"],
        exact_dp_every=exact_dp_every,
        exact_dp_rows=exact_dp_rows,
        eval_every=eval_every,
        ckpt_every=ckpt_every,
        log_every=log_every,
        cd_symmetry_aug=cd_symmetry_aug,
        profile_steady=profile_steady,
        resume=resume,
        warm_start_ckpt=warm_start_ckpt,
        max_wall_minutes=eff_wall_min,
        models_dir="/app/models",
        core_dir="/app/src/core",
        playok_jsonl=resolved_jsonl,
        human_train_jsonl=resolved_human_train,
        locked_val_uids_json=resolved_locked_val,
        self_play_pass_ckpt=resolved_self_pass,
        human_play_path=resolved_human_play,
        human_bundle_path=resolved_bundle,
        out_dir=out_dir,
        seed=seed,
    )

    summary = run_v12_online_training(cfg, commit_fn=vol.commit)

    if export_mode in ("v3", "v4", "both") and export_steps > 0:
        from export_v4_ihbn import distill_and_export

        ckpt_path = Path(out_dir) / "best_v12.pt"
        if not ckpt_path.is_file():
            ckpt_path = Path(out_dir) / "latest_v12.pt"
        export_dir = Path(out_dir) / "export"
        print(
            f"[modal_v12] launching post-train distillation & export: "
            f"ckpt={ckpt_path} mode={export_mode} steps={export_steps}",
            flush=True,
        )
        export_summary = distill_and_export(
            teacher_ckpt=ckpt_path,
            out_dir=export_dir,
            mode=export_mode,
            steps=export_steps,
            rollout_games=512,
            minibatch_size=min(1024, minibatch_size),
            models_dir="/app/models",
            core_dir="/app/src/core",
            playok_jsonl=resolved_jsonl,
            human_play_path=resolved_human_play,
            device_str="cuda",
            seed=seed + 100,
        )
        summary["export"] = export_summary

    vol.commit()
    return summary


def _build_ddp_torchrun_cmd(
    *,
    nproc: int,
    arch: str,
    d_model: int,
    n_heads: int,
    total_steps: int,
    batch_games: int,
    minibatch_size: int,
    steps_per_rollout: int,
    lr: float,
    lr_min: float,
    warmup_steps: int,
    auto_scale_lr: bool,
    weight_decay: float,
    frac_self: float,
    frac_league: float,
    frac_human: float,
    frac_heur: float,
    v13_league: bool = False,
    search_calibrated: bool = False,
    v13_mode: bool = False,
    mixed_targets: bool = False,
    pass_mask_frac: float | None = None,
    cohort_oracle: bool = False,
    human_zoo_frac: float = 0.0,
    human_zoo_mixed_frac: float = 0.30,
    human_play_paths: str = "",
    human_pass_paths: str = "",
    pfsp_beta: float = 0.0,
    multistep_rnad_eta: float = 0.0,
    value_target_mode: str = "mc",
    value_mc_blend: float = 0.50,
    trick_stratified_adv: bool = False,
    w_aux_hand_pts: float = 0.0,
    w_aux_moon_brier: float = 0.0,
    dropout: float,
    belief_logit_l2: float,
    real_playok_frac: float | None,
    w_ppo: float | None,
    w_entropy: float | None = None,
    w_anchor_policy_kl: float | None = None,
    anchor_policy_temp: float = 1.0,
    moon_threat_weight: float,
    w_rnad_kl: float | None,
    w_distill_start: float | None,
    w_distill_end: float | None,
    exact_dp_every: int,
    exact_dp_rows: int,
    eval_every: int,
    ckpt_every: int,
    log_every: int,
    compile_train: bool,
    compile_env: bool,
    fp8_linear: bool,
    fp8_recipe: str,
    async_rollout: bool,
    cd_symmetry_aug: bool,
    profile_steady: bool,
    resume: str,
    warm_start_ckpt: str = "",
    max_wall_minutes: float,
    out_dir: str,
    seed: int,
    resolved_jsonl: str,
    resolved_human_train: str,
    resolved_locked_val: str,
    resolved_self_pass: str,
    resolved_human_play: str,
    resolved_bundle: str,
) -> list[str]:
    v13_kw = _resolve_v13_league_params(
        v13_league=v13_league,
        search_calibrated=search_calibrated,
        v13_mode=v13_mode,
        mixed_targets=mixed_targets,
        pass_mask_frac=pass_mask_frac,
        cohort_oracle=cohort_oracle,
        human_zoo_frac=human_zoo_frac,
        human_zoo_mixed_frac=human_zoo_mixed_frac,
        human_play_paths=human_play_paths,
        human_pass_paths=human_pass_paths,
        pfsp_beta=pfsp_beta,
        multistep_rnad_eta=multistep_rnad_eta,
        value_target_mode=value_target_mode,
        value_mc_blend=value_mc_blend,
        trick_stratified_adv=trick_stratified_adv,
        w_aux_hand_pts=w_aux_hand_pts,
        w_aux_moon_brier=w_aux_moon_brier,
        w_rnad_kl=w_rnad_kl,
        w_distill_start=w_distill_start,
        w_distill_end=w_distill_end,
        w_ppo=w_ppo,
        w_entropy=w_entropy,
        real_playok_frac=real_playok_frac,
        w_anchor_policy_kl=w_anchor_policy_kl,
        anchor_policy_temp=anchor_policy_temp,
    )
    cmd = [
        "torchrun",
        "--standalone",
        f"--nproc_per_node={nproc}",
        "/app/ml/v12_online_train.py",
        "--arch", arch,
        "--total-steps", str(total_steps),
        "--batch-games", str(batch_games),
        "--minibatch-size", str(minibatch_size),
        "--steps-per-rollout", str(steps_per_rollout),
        "--lr", str(lr),
        "--lr-min", str(lr_min),
        "--warmup-steps", str(warmup_steps),
        "--weight-decay", str(weight_decay),
        "--frac-self", str(frac_self),
        "--frac-league", str(frac_league),
        "--frac-human", str(frac_human),
        "--frac-heur", str(frac_heur),
        "--dropout", str(dropout),
        "--belief-logit-l2", str(belief_logit_l2),
        "--real-playok-frac", str(v13_kw["real_playok_frac"]),
        "--w-ppo", str(v13_kw["w_ppo"]),
        "--w-entropy", str(v13_kw["w_entropy"]),
        "--moon-threat-weight", str(moon_threat_weight),
        "--w-rnad-kl", str(v13_kw["w_rnad_kl"]),
        "--w-distill-start", str(v13_kw["w_distill_start"]),
        "--w-distill-end", str(v13_kw["w_distill_end"]),
        "--exact-dp-every", str(exact_dp_every),
        "--exact-dp-rows", str(exact_dp_rows),
        "--eval-every", str(eval_every),
        "--ckpt-every", str(ckpt_every),
        "--log-every", str(log_every),
        "--resume", resume,
        "--max-wall-minutes", str(max_wall_minutes),
        "--models-dir", "/app/models",
        "--core-dir", "/app/src/core",
        "--out-dir", out_dir,
        "--seed", str(seed),
    ]
    if d_model > 0:
        cmd += ["--d-model", str(d_model)]
    if n_heads > 0:
        cmd += ["--n-heads", str(n_heads)]
    if auto_scale_lr:
        cmd.append("--auto-scale-lr")
    if fp8_linear:
        cmd += ["--fp8-linear", "--fp8-recipe", fp8_recipe]
    if async_rollout:
        cmd.append("--async-rollout")
    if v13_kw["search_calibrated"]:
        cmd.append("--search-calibrated")
    if v13_kw["w_anchor_policy_kl"] > 0.0:
        cmd += [
            "--w-anchor-policy-kl", str(v13_kw["w_anchor_policy_kl"]),
            "--anchor-policy-temp", str(v13_kw["anchor_policy_temp"]),
        ]
    if warm_start_ckpt:
        cmd += ["--warm-start-ckpt", warm_start_ckpt]
    if v13_kw["v13_mode"]:
        cmd.append("--v13-mode")
    if v13_kw["mixed_targets"]:
        cmd.append("--mixed-targets")
    if v13_kw["cohort_oracle"]:
        cmd.append("--cohort-oracle")
    if v13_kw["pass_mask_frac"] > 0.0:
        cmd += ["--pass-mask-frac", str(v13_kw["pass_mask_frac"])]
    if v13_kw["human_zoo_frac"] > 0.0:
        cmd += [
            "--human-zoo-frac", str(v13_kw["human_zoo_frac"]),
            "--human-zoo-mixed-frac", str(v13_kw["human_zoo_mixed_frac"]),
        ]
    if v13_kw["human_play_paths"]:
        cmd += ["--human-play-paths", v13_kw["human_play_paths"]]
    if v13_kw["human_pass_paths"]:
        cmd += ["--human-pass-paths", v13_kw["human_pass_paths"]]
    if v13_kw["pfsp_beta"] > 0.0:
        cmd += ["--pfsp-beta", str(v13_kw["pfsp_beta"])]
    if v13_kw["multistep_rnad_eta"] > 0.0:
        cmd += ["--multistep-rnad-eta", str(v13_kw["multistep_rnad_eta"])]
    if v13_kw["value_target_mode"] != "mc":
        cmd += [
            "--value-target-mode", str(v13_kw["value_target_mode"]),
            "--value-mc-blend", str(v13_kw["value_mc_blend"]),
        ]
    if v13_kw["trick_stratified_adv"]:
        cmd.append("--trick-stratified-adv")
    if v13_kw["w_aux_hand_pts"] > 0.0:
        cmd += ["--w-aux-hand-pts", str(v13_kw["w_aux_hand_pts"])]
    if v13_kw["w_aux_moon_brier"] > 0.0:
        cmd += ["--w-aux-moon-brier", str(v13_kw["w_aux_moon_brier"])]
    if resolved_jsonl:
        cmd += ["--playok-jsonl", resolved_jsonl]
    if resolved_human_train:
        cmd += ["--human-train-jsonl", resolved_human_train]
    if resolved_locked_val:
        cmd += ["--locked-val-uids-json", resolved_locked_val]
    if resolved_self_pass:
        cmd += ["--self-play-pass-ckpt", resolved_self_pass]
    if resolved_human_play:
        cmd += ["--human-play-path", resolved_human_play]
    if resolved_bundle:
        cmd += ["--human-bundle-path", resolved_bundle]
    if not compile_train:
        cmd.append("--no-compile")
    if not compile_env:
        cmd.append("--no-compile-env")
    if not cd_symmetry_aug:
        cmd.append("--no-cd-sym")
    if not profile_steady:
        cmd.append("--no-profile")
    return cmd


def _run_v12_ddp_impl(
    *,
    nproc: int = 4,
    arch: str = "v4c",
    d_model: int = 0,
    n_heads: int = 0,
    run_name: str = "v12_ddp4_v4c",
    total_steps: int = 4500,
    batch_games: int = 2048,
    minibatch_size: int = 4096,
    steps_per_rollout: int = 24,
    lr: float = 6e-4,
    lr_min: float = 3e-5,
    warmup_steps: int = 150,
    auto_scale_lr: bool = False,
    weight_decay: float = 3e-2,
    frac_self: float = 0.25,
    frac_league: float = 0.15,
    frac_human: float = 0.45,
    frac_heur: float = 0.15,
    v13_league: bool = False,
    human_zoo_frac: float = 0.0,
    human_zoo_mixed_frac: float = 0.30,
    human_play_paths: str = "",
    human_pass_paths: str = "",
    pfsp_beta: float = 0.0,
    multistep_rnad_eta: float = 0.0,
    value_target_mode: str = "mc",
    value_mc_blend: float = 0.50,
    trick_stratified_adv: bool = False,
    w_aux_hand_pts: float = 0.0,
    w_aux_moon_brier: float = 0.0,
    dropout: float = 0.08,
    belief_logit_l2: float = 1e-4,
    real_playok_frac: float = 0.01,
    w_ppo: float = 0.50,
    moon_threat_weight: float = 2.0,
    w_rnad_kl: float = 0.10,
    w_distill_start: float = 0.50,
    w_distill_end: float = 0.05,
    exact_dp_every: int = 64,
    exact_dp_rows: int = 32,
    eval_every: int = 200,
    ckpt_every: int = 200,
    log_every: int = 25,
    compile_train: bool = True,
    compile_env: bool = True,
    fp8_linear: bool = False,
    fp8_recipe: str = "rowwise",
    async_rollout: bool = False,
    cd_symmetry_aug: bool = True,
    profile_steady: bool = True,
    resume: str = "auto",
    max_wall_minutes: float = 155.0,
    default_wall_minutes: float = 155.0,
    playok_jsonl: str = "",
    human_train_jsonl: str = "",
    locked_val_uids_json: str = "",
    self_play_pass_ckpt: str = "",
    human_play_path: str = "",
    human_bundle_path: str = "",
    export_mode: str = "none",
    export_steps: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    vol.reload()
    _ensure_compiler_cache_dirs()
    sys.path.insert(0, "/app/ml")

    (
        resolved_jsonl,
        resolved_human_train,
        resolved_locked_val,
        resolved_self_pass,
        resolved_human_play,
        resolved_bundle,
    ) = _preflight_and_resolve_vol_assets(
        playok_jsonl,
        human_train_jsonl,
        locked_val_uids_json,
        self_play_pass_ckpt,
        human_play_path,
        human_bundle_path,
    )
    eff_wall_min = max_wall_minutes if max_wall_minutes > 0.0 else default_wall_minutes
    out_dir = f"/vol/runs/{run_name}"

    cmd = _build_ddp_torchrun_cmd(
        nproc=nproc,
        arch=arch,
        d_model=d_model,
        n_heads=n_heads,
        total_steps=total_steps,
        batch_games=batch_games,
        minibatch_size=minibatch_size,
        steps_per_rollout=steps_per_rollout,
        lr=lr,
        lr_min=lr_min,
        warmup_steps=warmup_steps,
        auto_scale_lr=auto_scale_lr,
        weight_decay=weight_decay,
        frac_self=frac_self,
        frac_league=frac_league,
        frac_human=frac_human,
        frac_heur=frac_heur,
        v13_league=v13_league,
        human_zoo_frac=human_zoo_frac,
        human_zoo_mixed_frac=human_zoo_mixed_frac,
        human_play_paths=human_play_paths,
        human_pass_paths=human_pass_paths,
        pfsp_beta=pfsp_beta,
        multistep_rnad_eta=multistep_rnad_eta,
        value_target_mode=value_target_mode,
        value_mc_blend=value_mc_blend,
        trick_stratified_adv=trick_stratified_adv,
        w_aux_hand_pts=w_aux_hand_pts,
        w_aux_moon_brier=w_aux_moon_brier,
        dropout=dropout,
        belief_logit_l2=belief_logit_l2,
        real_playok_frac=real_playok_frac,
        w_ppo=w_ppo,
        moon_threat_weight=moon_threat_weight,
        w_rnad_kl=w_rnad_kl,
        w_distill_start=w_distill_start,
        w_distill_end=w_distill_end,
        exact_dp_every=exact_dp_every,
        exact_dp_rows=exact_dp_rows,
        eval_every=eval_every,
        ckpt_every=ckpt_every,
        log_every=log_every,
        compile_train=compile_train,
        compile_env=compile_env,
        fp8_linear=fp8_linear,
        fp8_recipe=fp8_recipe,
        async_rollout=async_rollout,
        cd_symmetry_aug=cd_symmetry_aug,
        profile_steady=profile_steady,
        resume=resume,
        max_wall_minutes=eff_wall_min,
        out_dir=out_dir,
        seed=seed,
        resolved_jsonl=resolved_jsonl,
        resolved_human_train=resolved_human_train,
        resolved_locked_val=resolved_locked_val,
        resolved_self_pass=resolved_self_pass,
        resolved_human_play=resolved_human_play,
        resolved_bundle=resolved_bundle,
    )

    # Non-blocking background watchdog: commits Modal Volume whenever latest/best checkpoint advances
    # so preemptions or timeouts NEVER lose multi-GPU progress!
    stop_commit = threading.Event()

    def _commit_watchdog() -> None:
        out_p = Path(out_dir)
        last_mtimes: dict[str, float] = {}
        while not stop_commit.wait(15.0):
            changed = False
            for fname in ("latest_v12.pt", "best_v12.pt", "v12_summary.json"):
                fp = out_p / fname
                try:
                    if fp.is_file():
                        mt = fp.stat().st_mtime
                        if mt > last_mtimes.get(fname, 0.0):
                            last_mtimes[fname] = mt
                            changed = True
                except OSError:
                    pass
            if changed:
                try:
                    vol.commit()
                    print("[modal_v12_ddp] watchdog committed checkpoints to /vol", flush=True)
                except Exception as exc:
                    print(f"[modal_v12_ddp] watchdog commit warning: {exc}", flush=True)

    watchdog = threading.Thread(target=_commit_watchdog, daemon=True)
    watchdog.start()

    print(f"[modal_v12_ddp] launching: {' '.join(cmd)}", flush=True)
    try:
        proc = subprocess.Popen(cmd)
        rc = proc.wait()
    finally:
        stop_commit.set()
        watchdog.join(timeout=5.0)
        vol.commit()

    if rc != 0:
        raise RuntimeError(f"torchrun DDP failed with exit code {rc}")

    summary_path = Path(out_dir) / "v12_summary.json"
    summary: dict[str, Any] = json.loads(summary_path.read_text()) if summary_path.is_file() else {"out_dir": out_dir}
    if export_mode in ("v3", "v4", "both") and export_steps > 0:
        print(
            "[modal_v12_ddp] skipping in-container 1-GPU export to avoid idling multi-GPU workers; "
            "run separate 1xH100 `run_v12_export` instead.",
            flush=True,
        )
    return summary


@app.function(
    image=image,
    gpu="H100",
    timeout=7200,
    volumes={"/vol": vol},
)
def run_v12_single(
    arch: str = "v4a",
    d_model: int = 0,
    n_heads: int = 0,
    run_name: str = "v12_online_v4a",
    total_steps: int = 2000,
    batch_games: int = 2048,
    minibatch_size: int = 4096,
    steps_per_rollout: int = 24,
    lr: float = 4e-4,
    lr_min: float = 3e-5,
    warmup_steps: int = 50,
    auto_scale_lr: bool = False,
    weight_decay: float = 3e-2,
    frac_self: float = 0.25,
    frac_league: float = 0.15,
    frac_human: float = 0.45,
    frac_heur: float = 0.15,
    v13_league: bool = False,
    search_calibrated: bool = False,
    human_zoo_frac: float = 0.0,
    human_zoo_mixed_frac: float = 0.30,
    human_play_paths: str = "",
    human_pass_paths: str = "",
    pfsp_beta: float = 0.0,
    multistep_rnad_eta: float = 0.0,
    value_target_mode: str = "mc",
    value_mc_blend: float = 0.50,
    trick_stratified_adv: bool = False,
    w_aux_hand_pts: float = 0.0,
    w_aux_moon_brier: float = 0.0,
    dropout: float = 0.08,
    belief_logit_l2: float = 1e-4,
    real_playok_frac: float | None = None,
    w_ppo: float | None = None,
    w_entropy: float | None = None,
    w_anchor_policy_kl: float | None = None,
    anchor_policy_temp: float = 1.0,
    moon_threat_weight: float = 2.0,
    w_rnad_kl: float | None = None,
    w_distill_start: float | None = None,
    w_distill_end: float | None = None,
    exact_dp_every: int = 64,
    exact_dp_rows: int = 32,
    eval_every: int = 100,
    ckpt_every: int = 200,
    log_every: int = 25,
    compile_train: bool = True,
    compile_env: bool = True,
    fp8_linear: bool = False,
    fp8_recipe: str = "rowwise",
    async_rollout: bool = False,
    cd_symmetry_aug: bool = True,
    profile_steady: bool = True,
    resume: str = "auto",
    warm_start_ckpt: str = "",
    max_wall_minutes: float = 105.0,
    playok_jsonl: str = "",
    human_train_jsonl: str = "",
    locked_val_uids_json: str = "",
    self_play_pass_ckpt: str = "",
    human_play_path: str = "",
    human_bundle_path: str = "",
    export_mode: str = "none",
    export_steps: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    return _run_v12_single_impl(
        arch=arch,
        d_model=d_model,
        n_heads=n_heads,
        run_name=run_name,
        total_steps=total_steps,
        batch_games=batch_games,
        minibatch_size=minibatch_size,
        steps_per_rollout=steps_per_rollout,
        lr=lr,
        lr_min=lr_min,
        warmup_steps=warmup_steps,
        auto_scale_lr=auto_scale_lr,
        weight_decay=weight_decay,
        frac_self=frac_self,
        frac_league=frac_league,
        frac_human=frac_human,
        frac_heur=frac_heur,
        v13_league=v13_league,
        search_calibrated=search_calibrated,
        human_zoo_frac=human_zoo_frac,
        human_zoo_mixed_frac=human_zoo_mixed_frac,
        human_play_paths=human_play_paths,
        human_pass_paths=human_pass_paths,
        pfsp_beta=pfsp_beta,
        multistep_rnad_eta=multistep_rnad_eta,
        value_target_mode=value_target_mode,
        value_mc_blend=value_mc_blend,
        trick_stratified_adv=trick_stratified_adv,
        w_aux_hand_pts=w_aux_hand_pts,
        w_aux_moon_brier=w_aux_moon_brier,
        dropout=dropout,
        belief_logit_l2=belief_logit_l2,
        real_playok_frac=real_playok_frac,
        w_ppo=w_ppo,
        w_entropy=w_entropy,
        w_anchor_policy_kl=w_anchor_policy_kl,
        anchor_policy_temp=anchor_policy_temp,
        moon_threat_weight=moon_threat_weight,
        w_rnad_kl=w_rnad_kl,
        w_distill_start=w_distill_start,
        w_distill_end=w_distill_end,
        exact_dp_every=exact_dp_every,
        exact_dp_rows=exact_dp_rows,
        eval_every=eval_every,
        ckpt_every=ckpt_every,
        log_every=log_every,
        compile_train=compile_train,
        compile_env=compile_env,
        fp8_linear=fp8_linear,
        fp8_recipe=fp8_recipe,
        async_rollout=async_rollout,
        cd_symmetry_aug=cd_symmetry_aug,
        profile_steady=profile_steady,
        resume=resume,
        warm_start_ckpt=warm_start_ckpt,
        max_wall_minutes=max_wall_minutes,
        default_wall_minutes=105.0,
        playok_jsonl=playok_jsonl,
        human_train_jsonl=human_train_jsonl,
        locked_val_uids_json=locked_val_uids_json,
        self_play_pass_ckpt=self_play_pass_ckpt,
        human_play_path=human_play_path,
        human_bundle_path=human_bundle_path,
        export_mode=export_mode,
        export_steps=export_steps,
        seed=seed,
    )


@app.function(
    image=image_blackwell,
    gpu="B200",
    timeout=7200,
    volumes={"/vol": vol},
)
def run_v12_single_b200(
    arch: str = "v4c",
    d_model: int = 0,
    n_heads: int = 0,
    run_name: str = "v12_b200_v4c",
    total_steps: int = 2000,
    batch_games: int = 4096,
    minibatch_size: int = 8192,
    steps_per_rollout: int = 24,
    lr: float = 4e-4,
    lr_min: float = 3e-5,
    warmup_steps: int = 50,
    auto_scale_lr: bool = False,
    weight_decay: float = 3e-2,
    frac_self: float = 0.25,
    frac_league: float = 0.15,
    frac_human: float = 0.45,
    frac_heur: float = 0.15,
    v13_league: bool = False,
    search_calibrated: bool = False,
    human_zoo_frac: float = 0.0,
    human_zoo_mixed_frac: float = 0.30,
    human_play_paths: str = "",
    human_pass_paths: str = "",
    pfsp_beta: float = 0.0,
    multistep_rnad_eta: float = 0.0,
    value_target_mode: str = "mc",
    value_mc_blend: float = 0.50,
    trick_stratified_adv: bool = False,
    w_aux_hand_pts: float = 0.0,
    w_aux_moon_brier: float = 0.0,
    dropout: float = 0.08,
    belief_logit_l2: float = 1e-4,
    real_playok_frac: float | None = None,
    w_ppo: float | None = None,
    w_entropy: float | None = None,
    w_anchor_policy_kl: float | None = None,
    anchor_policy_temp: float = 1.0,
    moon_threat_weight: float = 2.0,
    w_rnad_kl: float | None = None,
    w_distill_start: float | None = None,
    w_distill_end: float | None = None,
    exact_dp_every: int = 64,
    exact_dp_rows: int = 32,
    eval_every: int = 100,
    ckpt_every: int = 200,
    log_every: int = 25,
    compile_train: bool = True,
    compile_env: bool = True,
    fp8_linear: bool = False,
    fp8_recipe: str = "rowwise",
    async_rollout: bool = False,
    cd_symmetry_aug: bool = True,
    profile_steady: bool = True,
    resume: str = "auto",
    warm_start_ckpt: str = "",
    max_wall_minutes: float = 105.0,
    playok_jsonl: str = "",
    human_train_jsonl: str = "",
    locked_val_uids_json: str = "",
    self_play_pass_ckpt: str = "",
    human_play_path: str = "",
    human_bundle_path: str = "",
    export_mode: str = "none",
    export_steps: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    return _run_v12_single_impl(
        arch=arch,
        d_model=d_model,
        n_heads=n_heads,
        run_name=run_name,
        total_steps=total_steps,
        batch_games=batch_games,
        minibatch_size=minibatch_size,
        steps_per_rollout=steps_per_rollout,
        lr=lr,
        lr_min=lr_min,
        warmup_steps=warmup_steps,
        auto_scale_lr=auto_scale_lr,
        weight_decay=weight_decay,
        frac_self=frac_self,
        frac_league=frac_league,
        frac_human=frac_human,
        frac_heur=frac_heur,
        v13_league=v13_league,
        search_calibrated=search_calibrated,
        human_zoo_frac=human_zoo_frac,
        human_zoo_mixed_frac=human_zoo_mixed_frac,
        human_play_paths=human_play_paths,
        human_pass_paths=human_pass_paths,
        pfsp_beta=pfsp_beta,
        multistep_rnad_eta=multistep_rnad_eta,
        value_target_mode=value_target_mode,
        value_mc_blend=value_mc_blend,
        trick_stratified_adv=trick_stratified_adv,
        w_aux_hand_pts=w_aux_hand_pts,
        w_aux_moon_brier=w_aux_moon_brier,
        dropout=dropout,
        belief_logit_l2=belief_logit_l2,
        real_playok_frac=real_playok_frac,
        w_ppo=w_ppo,
        w_entropy=w_entropy,
        w_anchor_policy_kl=w_anchor_policy_kl,
        anchor_policy_temp=anchor_policy_temp,
        moon_threat_weight=moon_threat_weight,
        w_rnad_kl=w_rnad_kl,
        w_distill_start=w_distill_start,
        w_distill_end=w_distill_end,
        exact_dp_every=exact_dp_every,
        exact_dp_rows=exact_dp_rows,
        eval_every=eval_every,
        ckpt_every=ckpt_every,
        log_every=log_every,
        compile_train=compile_train,
        compile_env=compile_env,
        fp8_linear=fp8_linear,
        fp8_recipe=fp8_recipe,
        async_rollout=async_rollout,
        cd_symmetry_aug=cd_symmetry_aug,
        profile_steady=profile_steady,
        resume=resume,
        warm_start_ckpt=warm_start_ckpt,
        max_wall_minutes=max_wall_minutes,
        default_wall_minutes=105.0,
        playok_jsonl=playok_jsonl,
        human_train_jsonl=human_train_jsonl,
        locked_val_uids_json=locked_val_uids_json,
        self_play_pass_ckpt=self_play_pass_ckpt,
        human_play_path=human_play_path,
        human_bundle_path=human_bundle_path,
        export_mode=export_mode,
        export_steps=export_steps,
        seed=seed,
    )


@app.function(
    image=image_blackwell,
    gpu="B200",
    timeout=14400,
    volumes={"/vol": vol},
)
def run_v13_b200_1(
    arch: str = "v4c",
    d_model: int = 384,
    n_heads: int = 6,
    run_name: str = "v13_b200_1_v4c",
    total_steps: int = 3000,
    batch_games: int = 4096,
    minibatch_size: int = 8192,
    steps_per_rollout: int = 24,
    lr: float = 4e-4,
    lr_min: float = 3e-5,
    warmup_steps: int = 50,
    auto_scale_lr: bool = True,
    weight_decay: float = 3e-2,
    frac_self: float = 0.25,
    frac_league: float = 0.15,
    frac_human: float = 0.45,
    frac_heur: float = 0.15,
    human_zoo_frac: float = 0.30,
    human_zoo_mixed_frac: float = 0.30,
    human_play_paths: str = "",
    human_pass_paths: str = "",
    pfsp_beta: float = 1.5,
    multistep_rnad_eta: float = 0.05,
    value_target_mode: str = "td_lambda_mc",
    value_mc_blend: float = 0.50,
    trick_stratified_adv: bool = True,
    w_aux_hand_pts: float = 0.50,
    w_aux_moon_brier: float = 0.35,
    pass_mask_frac: float = 0.15,
    dropout: float = 0.08,
    belief_logit_l2: float = 1e-4,
    real_playok_frac: float = 0.05,
    w_ppo: float = 0.50,
    moon_threat_weight: float = 2.0,
    w_rnad_kl: float = 0.0,
    w_distill_start: float = 0.50,
    w_distill_end: float = 0.0,
    exact_dp_every: int = 64,
    exact_dp_rows: int = 32,
    eval_every: int = 100,
    ckpt_every: int = 200,
    log_every: int = 25,
    compile_train: bool = True,
    compile_env: bool = True,
    fp8_linear: bool = False,
    fp8_recipe: str = "rowwise",
    async_rollout: bool = True,
    cd_symmetry_aug: bool = True,
    profile_steady: bool = True,
    resume: str = "auto",
    warm_start_ckpt: str = "",
    max_wall_minutes: float = 220.0,
    playok_jsonl: str = "",
    human_train_jsonl: str = "",
    locked_val_uids_json: str = "",
    self_play_pass_ckpt: str = "",
    human_play_path: str = "",
    human_bundle_path: str = "",
    export_mode: str = "none",
    export_steps: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    """Clean single-GPU (1xB200) Phase 0C-1 v13 League entrypoint (MB=8192, async rollout, sm_100-safe SDPA)."""
    return _run_v12_single_impl(
        arch=arch,
        d_model=d_model,
        n_heads=n_heads,
        run_name=run_name,
        total_steps=total_steps,
        batch_games=batch_games,
        minibatch_size=minibatch_size,
        steps_per_rollout=steps_per_rollout,
        lr=lr,
        lr_min=lr_min,
        warmup_steps=warmup_steps,
        auto_scale_lr=auto_scale_lr,
        weight_decay=weight_decay,
        frac_self=frac_self,
        frac_league=frac_league,
        frac_human=frac_human,
        frac_heur=frac_heur,
        v13_league=True,
        v13_mode=True,
        mixed_targets=True,
        pass_mask_frac=pass_mask_frac,
        cohort_oracle=True,
        human_zoo_frac=human_zoo_frac,
        human_zoo_mixed_frac=human_zoo_mixed_frac,
        human_play_paths=human_play_paths,
        human_pass_paths=human_pass_paths,
        pfsp_beta=pfsp_beta,
        multistep_rnad_eta=multistep_rnad_eta,
        value_target_mode=value_target_mode,
        value_mc_blend=value_mc_blend,
        trick_stratified_adv=trick_stratified_adv,
        w_aux_hand_pts=w_aux_hand_pts,
        w_aux_moon_brier=w_aux_moon_brier,
        dropout=dropout,
        belief_logit_l2=belief_logit_l2,
        real_playok_frac=real_playok_frac,
        w_ppo=w_ppo,
        moon_threat_weight=moon_threat_weight,
        w_rnad_kl=w_rnad_kl,
        w_distill_start=w_distill_start,
        w_distill_end=w_distill_end,
        exact_dp_every=exact_dp_every,
        exact_dp_rows=exact_dp_rows,
        eval_every=eval_every,
        ckpt_every=ckpt_every,
        log_every=log_every,
        compile_train=compile_train,
        compile_env=compile_env,
        fp8_linear=fp8_linear,
        fp8_recipe=fp8_recipe,
        async_rollout=async_rollout,
        cd_symmetry_aug=cd_symmetry_aug,
        profile_steady=profile_steady,
        resume=resume,
        warm_start_ckpt=warm_start_ckpt,
        max_wall_minutes=max_wall_minutes,
        default_wall_minutes=220.0,
        playok_jsonl=playok_jsonl,
        human_train_jsonl=human_train_jsonl,
        locked_val_uids_json=locked_val_uids_json,
        self_play_pass_ckpt=self_play_pass_ckpt,
        human_play_path=human_play_path,
        human_bundle_path=human_bundle_path,
        export_mode=export_mode,
        export_steps=export_steps,
        seed=seed,
    )


@app.function(
    image=image,
    gpu="H100",
    timeout=14400,
    volumes={"/vol": vol},
)
def run_v13_h100_1(
    arch: str = "v4c",
    d_model: int = 384,
    n_heads: int = 6,
    run_name: str = "v13_h100_1_v4c",
    total_steps: int = 3000,
    batch_games: int = 2048,
    minibatch_size: int = 8192,
    steps_per_rollout: int = 24,
    lr: float = 4e-4,
    lr_min: float = 3e-5,
    warmup_steps: int = 50,
    auto_scale_lr: bool = True,
    weight_decay: float = 3e-2,
    frac_self: float = 0.25,
    frac_league: float = 0.15,
    frac_human: float = 0.45,
    frac_heur: float = 0.15,
    human_zoo_frac: float = 0.30,
    human_zoo_mixed_frac: float = 0.30,
    human_play_paths: str = "",
    human_pass_paths: str = "",
    pfsp_beta: float = 1.5,
    multistep_rnad_eta: float = 0.05,
    value_target_mode: str = "td_lambda_mc",
    value_mc_blend: float = 0.50,
    trick_stratified_adv: bool = True,
    w_aux_hand_pts: float = 0.50,
    w_aux_moon_brier: float = 0.35,
    pass_mask_frac: float = 0.15,
    dropout: float = 0.08,
    belief_logit_l2: float = 1e-4,
    real_playok_frac: float = 0.05,
    w_ppo: float = 0.50,
    moon_threat_weight: float = 2.0,
    w_rnad_kl: float = 0.0,
    w_distill_start: float = 0.50,
    w_distill_end: float = 0.0,
    exact_dp_every: int = 64,
    exact_dp_rows: int = 32,
    eval_every: int = 100,
    ckpt_every: int = 200,
    log_every: int = 25,
    compile_train: bool = True,
    compile_env: bool = True,
    fp8_linear: bool = False,
    fp8_recipe: str = "rowwise",
    async_rollout: bool = True,
    cd_symmetry_aug: bool = True,
    profile_steady: bool = True,
    resume: str = "auto",
    warm_start_ckpt: str = "",
    max_wall_minutes: float = 220.0,
    playok_jsonl: str = "",
    human_train_jsonl: str = "",
    locked_val_uids_json: str = "",
    self_play_pass_ckpt: str = "",
    human_play_path: str = "",
    human_bundle_path: str = "",
    export_mode: str = "none",
    export_steps: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    """Clean single-GPU (1xH100) Phase 0C-1 v13 League entrypoint (MB=8192, async rollout)."""
    return _run_v12_single_impl(
        arch=arch,
        d_model=d_model,
        n_heads=n_heads,
        run_name=run_name,
        total_steps=total_steps,
        batch_games=batch_games,
        minibatch_size=minibatch_size,
        steps_per_rollout=steps_per_rollout,
        lr=lr,
        lr_min=lr_min,
        warmup_steps=warmup_steps,
        auto_scale_lr=auto_scale_lr,
        weight_decay=weight_decay,
        frac_self=frac_self,
        frac_league=frac_league,
        frac_human=frac_human,
        frac_heur=frac_heur,
        v13_league=True,
        v13_mode=True,
        mixed_targets=True,
        pass_mask_frac=pass_mask_frac,
        cohort_oracle=True,
        human_zoo_frac=human_zoo_frac,
        human_zoo_mixed_frac=human_zoo_mixed_frac,
        human_play_paths=human_play_paths,
        human_pass_paths=human_pass_paths,
        pfsp_beta=pfsp_beta,
        multistep_rnad_eta=multistep_rnad_eta,
        value_target_mode=value_target_mode,
        value_mc_blend=value_mc_blend,
        trick_stratified_adv=trick_stratified_adv,
        w_aux_hand_pts=w_aux_hand_pts,
        w_aux_moon_brier=w_aux_moon_brier,
        dropout=dropout,
        belief_logit_l2=belief_logit_l2,
        real_playok_frac=real_playok_frac,
        w_ppo=w_ppo,
        moon_threat_weight=moon_threat_weight,
        w_rnad_kl=w_rnad_kl,
        w_distill_start=w_distill_start,
        w_distill_end=w_distill_end,
        exact_dp_every=exact_dp_every,
        exact_dp_rows=exact_dp_rows,
        eval_every=eval_every,
        ckpt_every=ckpt_every,
        log_every=log_every,
        compile_train=compile_train,
        compile_env=compile_env,
        fp8_linear=fp8_linear,
        fp8_recipe=fp8_recipe,
        async_rollout=async_rollout,
        cd_symmetry_aug=cd_symmetry_aug,
        profile_steady=profile_steady,
        resume=resume,
        warm_start_ckpt=warm_start_ckpt,
        max_wall_minutes=max_wall_minutes,
        default_wall_minutes=220.0,
        playok_jsonl=playok_jsonl,
        human_train_jsonl=human_train_jsonl,
        locked_val_uids_json=locked_val_uids_json,
        self_play_pass_ckpt=self_play_pass_ckpt,
        human_play_path=human_play_path,
        human_bundle_path=human_bundle_path,
        export_mode=export_mode,
        export_steps=export_steps,
        seed=seed,
    )


@app.function(
    image=image_blackwell,
    gpu="B200",
    timeout=14400,
    volumes={"/vol": vol},
)
def run_v14_b200_1(
    warm_start_ckpt: str = "/vol/runs/v12_b200x8_v4c384/best_v12.pt",
    arch: str = "v4c",
    d_model: int = 384,
    n_heads: int = 6,
    run_name: str = "v14_search_cal_b200_1",
    total_steps: int = 2000,
    batch_games: int = 4096,
    minibatch_size: int = 8192,
    steps_per_rollout: int = 24,
    lr: float = 2e-4,
    lr_min: float = 2e-5,
    warmup_steps: int = 50,
    auto_scale_lr: bool = False,
    weight_decay: float = 3e-2,
    frac_self: float = 0.25,
    frac_league: float = 0.15,
    frac_human: float = 0.45,
    frac_heur: float = 0.15,
    human_zoo_frac: float = 0.30,
    human_zoo_mixed_frac: float = 0.30,
    human_play_paths: str = "",
    human_pass_paths: str = "",
    pfsp_beta: float = 1.5,
    multistep_rnad_eta: float = 0.05,
    value_target_mode: str = "td_lambda_mc",
    value_mc_blend: float = 0.50,
    trick_stratified_adv: bool = True,
    w_aux_hand_pts: float = 0.50,
    w_aux_moon_brier: float = 0.35,
    pass_mask_frac: float = 0.15,
    dropout: float = 0.08,
    belief_logit_l2: float = 1e-4,
    real_playok_frac: float = 0.06,
    w_ppo: float = 0.25,
    w_entropy: float = 0.020,
    w_anchor_policy_kl: float = 0.35,
    anchor_policy_temp: float = 1.0,
    moon_threat_weight: float = 2.0,
    w_rnad_kl: float = 0.0,
    w_distill_start: float = 0.20,
    w_distill_end: float = 0.05,
    exact_dp_every: int = 64,
    exact_dp_rows: int = 32,
    eval_every: int = 100,
    ckpt_every: int = 200,
    log_every: int = 25,
    compile_train: bool = True,
    compile_env: bool = True,
    fp8_linear: bool = False,
    fp8_recipe: str = "rowwise",
    async_rollout: bool = True,
    cd_symmetry_aug: bool = True,
    profile_steady: bool = True,
    resume: str = "auto",
    max_wall_minutes: float = 220.0,
    playok_jsonl: str = "",
    human_train_jsonl: str = "",
    locked_val_uids_json: str = "",
    self_play_pass_ckpt: str = "",
    human_play_path: str = "",
    human_bundle_path: str = "",
    export_mode: str = "none",
    export_steps: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    """Single-GPU (1xB200) v14 Search-Calibrated Teacher warm-started from shipped v12 with policy KL anchor."""
    return _run_v12_single_impl(
        arch=arch,
        d_model=d_model,
        n_heads=n_heads,
        run_name=run_name,
        total_steps=total_steps,
        batch_games=batch_games,
        minibatch_size=minibatch_size,
        steps_per_rollout=steps_per_rollout,
        lr=lr,
        lr_min=lr_min,
        warmup_steps=warmup_steps,
        auto_scale_lr=auto_scale_lr,
        weight_decay=weight_decay,
        frac_self=frac_self,
        frac_league=frac_league,
        frac_human=frac_human,
        frac_heur=frac_heur,
        v13_league=True,
        search_calibrated=True,
        v13_mode=True,
        mixed_targets=True,
        pass_mask_frac=pass_mask_frac,
        cohort_oracle=True,
        human_zoo_frac=human_zoo_frac,
        human_zoo_mixed_frac=human_zoo_mixed_frac,
        human_play_paths=human_play_paths,
        human_pass_paths=human_pass_paths,
        pfsp_beta=pfsp_beta,
        multistep_rnad_eta=multistep_rnad_eta,
        value_target_mode=value_target_mode,
        value_mc_blend=value_mc_blend,
        trick_stratified_adv=trick_stratified_adv,
        w_aux_hand_pts=w_aux_hand_pts,
        w_aux_moon_brier=w_aux_moon_brier,
        dropout=dropout,
        belief_logit_l2=belief_logit_l2,
        real_playok_frac=real_playok_frac,
        w_ppo=w_ppo,
        w_entropy=w_entropy,
        w_anchor_policy_kl=w_anchor_policy_kl,
        anchor_policy_temp=anchor_policy_temp,
        moon_threat_weight=moon_threat_weight,
        w_rnad_kl=w_rnad_kl,
        w_distill_start=w_distill_start,
        w_distill_end=w_distill_end,
        exact_dp_every=exact_dp_every,
        exact_dp_rows=exact_dp_rows,
        eval_every=eval_every,
        ckpt_every=ckpt_every,
        log_every=log_every,
        compile_train=compile_train,
        compile_env=compile_env,
        fp8_linear=fp8_linear,
        fp8_recipe=fp8_recipe,
        async_rollout=async_rollout,
        cd_symmetry_aug=cd_symmetry_aug,
        profile_steady=profile_steady,
        resume=resume,
        warm_start_ckpt=warm_start_ckpt,
        max_wall_minutes=max_wall_minutes,
        default_wall_minutes=220.0,
        playok_jsonl=playok_jsonl,
        human_train_jsonl=human_train_jsonl,
        locked_val_uids_json=locked_val_uids_json,
        self_play_pass_ckpt=self_play_pass_ckpt,
        human_play_path=human_play_path,
        human_bundle_path=human_bundle_path,
        export_mode=export_mode,
        export_steps=export_steps,
        seed=seed,
    )


@app.function(
    image=image,
    gpu="H100",
    timeout=14400,
    volumes={"/vol": vol},
)
def run_v14_h100_1(
    warm_start_ckpt: str = "/vol/runs/v12_b200x8_v4c384/best_v12.pt",
    arch: str = "v4c",
    d_model: int = 384,
    n_heads: int = 6,
    run_name: str = "v14_search_cal_h100_1",
    total_steps: int = 2000,
    batch_games: int = 2048,
    minibatch_size: int = 8192,
    steps_per_rollout: int = 24,
    lr: float = 2e-4,
    lr_min: float = 2e-5,
    warmup_steps: int = 50,
    auto_scale_lr: bool = False,
    weight_decay: float = 3e-2,
    frac_self: float = 0.25,
    frac_league: float = 0.15,
    frac_human: float = 0.45,
    frac_heur: float = 0.15,
    human_zoo_frac: float = 0.30,
    human_zoo_mixed_frac: float = 0.30,
    human_play_paths: str = "",
    human_pass_paths: str = "",
    pfsp_beta: float = 1.5,
    multistep_rnad_eta: float = 0.05,
    value_target_mode: str = "td_lambda_mc",
    value_mc_blend: float = 0.50,
    trick_stratified_adv: bool = True,
    w_aux_hand_pts: float = 0.50,
    w_aux_moon_brier: float = 0.35,
    pass_mask_frac: float = 0.15,
    dropout: float = 0.08,
    belief_logit_l2: float = 1e-4,
    real_playok_frac: float = 0.06,
    w_ppo: float = 0.25,
    w_entropy: float = 0.020,
    w_anchor_policy_kl: float = 0.35,
    anchor_policy_temp: float = 1.0,
    moon_threat_weight: float = 2.0,
    w_rnad_kl: float = 0.0,
    w_distill_start: float = 0.20,
    w_distill_end: float = 0.05,
    exact_dp_every: int = 64,
    exact_dp_rows: int = 32,
    eval_every: int = 100,
    ckpt_every: int = 200,
    log_every: int = 25,
    compile_train: bool = True,
    compile_env: bool = True,
    fp8_linear: bool = False,
    fp8_recipe: str = "rowwise",
    async_rollout: bool = True,
    cd_symmetry_aug: bool = True,
    profile_steady: bool = True,
    resume: str = "auto",
    max_wall_minutes: float = 220.0,
    playok_jsonl: str = "",
    human_train_jsonl: str = "",
    locked_val_uids_json: str = "",
    self_play_pass_ckpt: str = "",
    human_play_path: str = "",
    human_bundle_path: str = "",
    export_mode: str = "none",
    export_steps: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    """Single-GPU (1xH100) v14 Search-Calibrated Teacher warm-started from shipped v12 with policy KL anchor."""
    return _run_v12_single_impl(
        arch=arch,
        d_model=d_model,
        n_heads=n_heads,
        run_name=run_name,
        total_steps=total_steps,
        batch_games=batch_games,
        minibatch_size=minibatch_size,
        steps_per_rollout=steps_per_rollout,
        lr=lr,
        lr_min=lr_min,
        warmup_steps=warmup_steps,
        auto_scale_lr=auto_scale_lr,
        weight_decay=weight_decay,
        frac_self=frac_self,
        frac_league=frac_league,
        frac_human=frac_human,
        frac_heur=frac_heur,
        v13_league=True,
        search_calibrated=True,
        v13_mode=True,
        mixed_targets=True,
        pass_mask_frac=pass_mask_frac,
        cohort_oracle=True,
        human_zoo_frac=human_zoo_frac,
        human_zoo_mixed_frac=human_zoo_mixed_frac,
        human_play_paths=human_play_paths,
        human_pass_paths=human_pass_paths,
        pfsp_beta=pfsp_beta,
        multistep_rnad_eta=multistep_rnad_eta,
        value_target_mode=value_target_mode,
        value_mc_blend=value_mc_blend,
        trick_stratified_adv=trick_stratified_adv,
        w_aux_hand_pts=w_aux_hand_pts,
        w_aux_moon_brier=w_aux_moon_brier,
        dropout=dropout,
        belief_logit_l2=belief_logit_l2,
        real_playok_frac=real_playok_frac,
        w_ppo=w_ppo,
        w_entropy=w_entropy,
        w_anchor_policy_kl=w_anchor_policy_kl,
        anchor_policy_temp=anchor_policy_temp,
        moon_threat_weight=moon_threat_weight,
        w_rnad_kl=w_rnad_kl,
        w_distill_start=w_distill_start,
        w_distill_end=w_distill_end,
        exact_dp_every=exact_dp_every,
        exact_dp_rows=exact_dp_rows,
        eval_every=eval_every,
        ckpt_every=ckpt_every,
        log_every=log_every,
        compile_train=compile_train,
        compile_env=compile_env,
        fp8_linear=fp8_linear,
        fp8_recipe=fp8_recipe,
        async_rollout=async_rollout,
        cd_symmetry_aug=cd_symmetry_aug,
        profile_steady=profile_steady,
        resume=resume,
        warm_start_ckpt=warm_start_ckpt,
        max_wall_minutes=max_wall_minutes,
        default_wall_minutes=220.0,
        playok_jsonl=playok_jsonl,
        human_train_jsonl=human_train_jsonl,
        locked_val_uids_json=locked_val_uids_json,
        self_play_pass_ckpt=self_play_pass_ckpt,
        human_play_path=human_play_path,
        human_bundle_path=human_bundle_path,
        export_mode=export_mode,
        export_steps=export_steps,
        seed=seed,
    )


@app.function(
    image=image,
    gpu="H100:4",
    timeout=10800,
    volumes={"/vol": vol},
)
def run_v12_ddp(
    nproc: int = 4,
    arch: str = "v4c",
    d_model: int = 0,
    n_heads: int = 0,
    run_name: str = "v12_ddp4_v4c",
    total_steps: int = 4500,
    batch_games: int = 2048,
    minibatch_size: int = 4096,
    steps_per_rollout: int = 24,
    lr: float = 6e-4,
    lr_min: float = 3e-5,
    warmup_steps: int = 150,
    auto_scale_lr: bool = False,
    weight_decay: float = 3e-2,
    frac_self: float = 0.25,
    frac_league: float = 0.15,
    frac_human: float = 0.45,
    frac_heur: float = 0.15,
    v13_league: bool = False,
    human_zoo_frac: float = 0.0,
    human_zoo_mixed_frac: float = 0.30,
    human_play_paths: str = "",
    human_pass_paths: str = "",
    pfsp_beta: float = 0.0,
    multistep_rnad_eta: float = 0.0,
    value_target_mode: str = "mc",
    value_mc_blend: float = 0.50,
    trick_stratified_adv: bool = False,
    w_aux_hand_pts: float = 0.0,
    w_aux_moon_brier: float = 0.0,
    dropout: float = 0.08,
    belief_logit_l2: float = 1e-4,
    real_playok_frac: float = 0.01,
    w_ppo: float = 0.50,
    moon_threat_weight: float = 2.0,
    w_rnad_kl: float = 0.10,
    w_distill_start: float = 0.50,
    w_distill_end: float = 0.05,
    exact_dp_every: int = 64,
    exact_dp_rows: int = 32,
    eval_every: int = 200,
    ckpt_every: int = 200,
    log_every: int = 25,
    compile_train: bool = True,
    compile_env: bool = True,
    fp8_linear: bool = False,
    fp8_recipe: str = "rowwise",
    async_rollout: bool = False,
    cd_symmetry_aug: bool = True,
    profile_steady: bool = True,
    resume: str = "auto",
    max_wall_minutes: float = 155.0,
    playok_jsonl: str = "",
    human_train_jsonl: str = "",
    locked_val_uids_json: str = "",
    self_play_pass_ckpt: str = "",
    human_play_path: str = "",
    human_bundle_path: str = "",
    export_mode: str = "none",
    export_steps: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    return _run_v12_ddp_impl(
        nproc=nproc,
        arch=arch,
        d_model=d_model,
        n_heads=n_heads,
        run_name=run_name,
        total_steps=total_steps,
        batch_games=batch_games,
        minibatch_size=minibatch_size,
        steps_per_rollout=steps_per_rollout,
        lr=lr,
        lr_min=lr_min,
        warmup_steps=warmup_steps,
        auto_scale_lr=auto_scale_lr,
        weight_decay=weight_decay,
        frac_self=frac_self,
        frac_league=frac_league,
        frac_human=frac_human,
        frac_heur=frac_heur,
        v13_league=v13_league,
        human_zoo_frac=human_zoo_frac,
        human_zoo_mixed_frac=human_zoo_mixed_frac,
        human_play_paths=human_play_paths,
        human_pass_paths=human_pass_paths,
        pfsp_beta=pfsp_beta,
        multistep_rnad_eta=multistep_rnad_eta,
        value_target_mode=value_target_mode,
        value_mc_blend=value_mc_blend,
        trick_stratified_adv=trick_stratified_adv,
        w_aux_hand_pts=w_aux_hand_pts,
        w_aux_moon_brier=w_aux_moon_brier,
        dropout=dropout,
        belief_logit_l2=belief_logit_l2,
        real_playok_frac=real_playok_frac,
        w_ppo=w_ppo,
        moon_threat_weight=moon_threat_weight,
        w_rnad_kl=w_rnad_kl,
        w_distill_start=w_distill_start,
        w_distill_end=w_distill_end,
        exact_dp_every=exact_dp_every,
        exact_dp_rows=exact_dp_rows,
        eval_every=eval_every,
        ckpt_every=ckpt_every,
        log_every=log_every,
        compile_train=compile_train,
        compile_env=compile_env,
        fp8_linear=fp8_linear,
        fp8_recipe=fp8_recipe,
        async_rollout=async_rollout,
        cd_symmetry_aug=cd_symmetry_aug,
        profile_steady=profile_steady,
        resume=resume,
        max_wall_minutes=max_wall_minutes,
        default_wall_minutes=155.0,
        playok_jsonl=playok_jsonl,
        human_train_jsonl=human_train_jsonl,
        locked_val_uids_json=locked_val_uids_json,
        self_play_pass_ckpt=self_play_pass_ckpt,
        human_play_path=human_play_path,
        human_bundle_path=human_bundle_path,
        export_mode=export_mode,
        export_steps=export_steps,
        seed=seed,
    )


@app.function(
    image=image,
    gpu="H200:8",
    timeout=14400,
    volumes={"/vol": vol},
)
def run_v12_ddp_h200_8(
    nproc: int = 8,
    arch: str = "v4c",
    d_model: int = 384,
    n_heads: int = 6,
    run_name: str = "v12_h200x8_v4c",
    total_steps: int = 6000,
    batch_games: int = 4096,
    minibatch_size: int = 8192,
    steps_per_rollout: int = 24,
    lr: float = 4e-4,
    lr_min: float = 3e-5,
    warmup_steps: int = 50,
    auto_scale_lr: bool = False,
    weight_decay: float = 3e-2,
    frac_self: float = 0.25,
    frac_league: float = 0.15,
    frac_human: float = 0.45,
    frac_heur: float = 0.15,
    v13_league: bool = False,
    human_zoo_frac: float = 0.0,
    human_zoo_mixed_frac: float = 0.30,
    human_play_paths: str = "",
    human_pass_paths: str = "",
    pfsp_beta: float = 0.0,
    multistep_rnad_eta: float = 0.0,
    value_target_mode: str = "mc",
    value_mc_blend: float = 0.50,
    trick_stratified_adv: bool = False,
    w_aux_hand_pts: float = 0.0,
    w_aux_moon_brier: float = 0.0,
    dropout: float = 0.08,
    belief_logit_l2: float = 1e-4,
    real_playok_frac: float = 0.01,
    w_ppo: float = 0.50,
    moon_threat_weight: float = 2.0,
    w_rnad_kl: float = 0.10,
    w_distill_start: float = 0.50,
    w_distill_end: float = 0.05,
    exact_dp_every: int = 64,
    exact_dp_rows: int = 32,
    eval_every: int = 200,
    ckpt_every: int = 200,
    log_every: int = 25,
    compile_train: bool = True,
    compile_env: bool = True,
    fp8_linear: bool = False,
    fp8_recipe: str = "rowwise",
    async_rollout: bool = False,
    cd_symmetry_aug: bool = True,
    profile_steady: bool = True,
    resume: str = "auto",
    max_wall_minutes: float = 220.0,
    playok_jsonl: str = "",
    human_train_jsonl: str = "",
    locked_val_uids_json: str = "",
    self_play_pass_ckpt: str = "",
    human_play_path: str = "",
    human_bundle_path: str = "",
    export_mode: str = "none",
    export_steps: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    return _run_v12_ddp_impl(
        nproc=nproc,
        arch=arch,
        d_model=d_model,
        n_heads=n_heads,
        run_name=run_name,
        total_steps=total_steps,
        batch_games=batch_games,
        minibatch_size=minibatch_size,
        steps_per_rollout=steps_per_rollout,
        lr=lr,
        lr_min=lr_min,
        warmup_steps=warmup_steps,
        auto_scale_lr=auto_scale_lr,
        weight_decay=weight_decay,
        frac_self=frac_self,
        frac_league=frac_league,
        frac_human=frac_human,
        frac_heur=frac_heur,
        v13_league=v13_league,
        human_zoo_frac=human_zoo_frac,
        human_zoo_mixed_frac=human_zoo_mixed_frac,
        human_play_paths=human_play_paths,
        human_pass_paths=human_pass_paths,
        pfsp_beta=pfsp_beta,
        multistep_rnad_eta=multistep_rnad_eta,
        value_target_mode=value_target_mode,
        value_mc_blend=value_mc_blend,
        trick_stratified_adv=trick_stratified_adv,
        w_aux_hand_pts=w_aux_hand_pts,
        w_aux_moon_brier=w_aux_moon_brier,
        dropout=dropout,
        belief_logit_l2=belief_logit_l2,
        real_playok_frac=real_playok_frac,
        w_ppo=w_ppo,
        moon_threat_weight=moon_threat_weight,
        w_rnad_kl=w_rnad_kl,
        w_distill_start=w_distill_start,
        w_distill_end=w_distill_end,
        exact_dp_every=exact_dp_every,
        exact_dp_rows=exact_dp_rows,
        eval_every=eval_every,
        ckpt_every=ckpt_every,
        log_every=log_every,
        compile_train=compile_train,
        compile_env=compile_env,
        fp8_linear=fp8_linear,
        fp8_recipe=fp8_recipe,
        async_rollout=async_rollout,
        cd_symmetry_aug=cd_symmetry_aug,
        profile_steady=profile_steady,
        resume=resume,
        max_wall_minutes=max_wall_minutes,
        default_wall_minutes=220.0,
        playok_jsonl=playok_jsonl,
        human_train_jsonl=human_train_jsonl,
        locked_val_uids_json=locked_val_uids_json,
        self_play_pass_ckpt=self_play_pass_ckpt,
        human_play_path=human_play_path,
        human_bundle_path=human_bundle_path,
        export_mode=export_mode,
        export_steps=export_steps,
        seed=seed,
    )


@app.function(
    image=image_blackwell,
    gpu="B200:8",
    timeout=21600,
    volumes={"/vol": vol},
)
def run_v12_ddp_b200_8(
    nproc: int = 8,
    arch: str = "v4c",
    d_model: int = 512,
    n_heads: int = 8,
    run_name: str = "v12_b200x8_v4c",
    total_steps: int = 8000,
    batch_games: int = 4096,
    minibatch_size: int = 8192,
    steps_per_rollout: int = 24,
    lr: float = 4e-4,
    lr_min: float = 3e-5,
    warmup_steps: int = 50,
    auto_scale_lr: bool = False,
    weight_decay: float = 3e-2,
    frac_self: float = 0.25,
    frac_league: float = 0.15,
    frac_human: float = 0.45,
    frac_heur: float = 0.15,
    v13_league: bool = False,
    human_zoo_frac: float = 0.0,
    human_zoo_mixed_frac: float = 0.30,
    human_play_paths: str = "",
    human_pass_paths: str = "",
    pfsp_beta: float = 0.0,
    multistep_rnad_eta: float = 0.0,
    value_target_mode: str = "mc",
    value_mc_blend: float = 0.50,
    trick_stratified_adv: bool = False,
    w_aux_hand_pts: float = 0.0,
    w_aux_moon_brier: float = 0.0,
    dropout: float = 0.08,
    belief_logit_l2: float = 1e-4,
    real_playok_frac: float = 0.01,
    w_ppo: float = 0.50,
    moon_threat_weight: float = 2.0,
    w_rnad_kl: float = 0.10,
    w_distill_start: float = 0.50,
    w_distill_end: float = 0.05,
    exact_dp_every: int = 64,
    exact_dp_rows: int = 32,
    eval_every: int = 200,
    ckpt_every: int = 200,
    log_every: int = 25,
    compile_train: bool = True,
    compile_env: bool = True,
    fp8_linear: bool = False,
    fp8_recipe: str = "rowwise",
    async_rollout: bool = False,
    cd_symmetry_aug: bool = True,
    profile_steady: bool = True,
    resume: str = "auto",
    max_wall_minutes: float = 335.0,
    playok_jsonl: str = "",
    human_train_jsonl: str = "",
    locked_val_uids_json: str = "",
    self_play_pass_ckpt: str = "",
    human_play_path: str = "",
    human_bundle_path: str = "",
    export_mode: str = "none",
    export_steps: int = 0,
    seed: int = 42,
) -> dict[str, Any]:
    return _run_v12_ddp_impl(
        nproc=nproc,
        arch=arch,
        d_model=d_model,
        n_heads=n_heads,
        run_name=run_name,
        total_steps=total_steps,
        batch_games=batch_games,
        minibatch_size=minibatch_size,
        steps_per_rollout=steps_per_rollout,
        lr=lr,
        lr_min=lr_min,
        warmup_steps=warmup_steps,
        auto_scale_lr=auto_scale_lr,
        weight_decay=weight_decay,
        frac_self=frac_self,
        frac_league=frac_league,
        frac_human=frac_human,
        frac_heur=frac_heur,
        v13_league=v13_league,
        human_zoo_frac=human_zoo_frac,
        human_zoo_mixed_frac=human_zoo_mixed_frac,
        human_play_paths=human_play_paths,
        human_pass_paths=human_pass_paths,
        pfsp_beta=pfsp_beta,
        multistep_rnad_eta=multistep_rnad_eta,
        value_target_mode=value_target_mode,
        value_mc_blend=value_mc_blend,
        trick_stratified_adv=trick_stratified_adv,
        w_aux_hand_pts=w_aux_hand_pts,
        w_aux_moon_brier=w_aux_moon_brier,
        dropout=dropout,
        belief_logit_l2=belief_logit_l2,
        real_playok_frac=real_playok_frac,
        w_ppo=w_ppo,
        moon_threat_weight=moon_threat_weight,
        w_rnad_kl=w_rnad_kl,
        w_distill_start=w_distill_start,
        w_distill_end=w_distill_end,
        exact_dp_every=exact_dp_every,
        exact_dp_rows=exact_dp_rows,
        eval_every=eval_every,
        ckpt_every=ckpt_every,
        log_every=log_every,
        compile_train=compile_train,
        compile_env=compile_env,
        fp8_linear=fp8_linear,
        fp8_recipe=fp8_recipe,
        async_rollout=async_rollout,
        cd_symmetry_aug=cd_symmetry_aug,
        profile_steady=profile_steady,
        resume=resume,
        max_wall_minutes=max_wall_minutes,
        default_wall_minutes=335.0,
        playok_jsonl=playok_jsonl,
        human_train_jsonl=human_train_jsonl,
        locked_val_uids_json=locked_val_uids_json,
        self_play_pass_ckpt=self_play_pass_ckpt,
        human_play_path=human_play_path,
        human_bundle_path=human_bundle_path,
        export_mode=export_mode,
        export_steps=export_steps,
        seed=seed,
    )


@app.function(
    image=image,
    gpu="H100",
    timeout=3600,
    volumes={"/vol": vol},
)
def run_v12_export(
    teacher_ckpt: str,
    run_name: str = "v12_export",
    arch_override: str = "",
    mode: str = "both",
    steps: int = 4000,
    rollout_games: int = 512,
    minibatch_size: int = 2048,
    lr: float = 6e-4,
    playok_jsonl: str = "",
    human_train_jsonl: str = "",
    locked_val_uids_json: str = "",
    human_play_path: str = "",
    human_bundle_path: str = "",
    seed: int = 42,
) -> dict[str, Any]:
    vol.reload()
    sys.path.insert(0, "/app/ml")

    resolved_jsonl, resolved_htrain, resolved_locked, _, resolved_human_play, resolved_bundle = (
        _preflight_and_resolve_vol_assets(
            playok_jsonl,
            human_train_jsonl,
            locked_val_uids_json,
            "",
            human_play_path,
            human_bundle_path,
        )
    )
    from export_v4_ihbn import distill_and_export

    out_dir = Path("/vol/runs") / run_name / "export"
    summary = distill_and_export(
        teacher_ckpt=teacher_ckpt,
        out_dir=out_dir,
        mode=mode,
        arch_override=arch_override,
        steps=steps,
        rollout_games=rollout_games,
        minibatch_size=minibatch_size,
        lr=lr,
        models_dir="/app/models",
        core_dir="/app/src/core",
        playok_jsonl=resolved_jsonl,
        human_train_jsonl=resolved_htrain,
        locked_val_uids_json=resolved_locked,
        human_bundle_path=resolved_bundle,
        human_play_path=resolved_human_play,
        device_str="cuda",
        seed=seed,
    )
    vol.commit()
    return summary


@app.function(
    image=image,
    gpu="H100",
    timeout=3600,
    volumes={"/vol": vol},
)
def run_pass_v5_train(
    teacher_v4_ckpt: str,
    run_name: str = "v14_pass_v5",
    steps: int = 600,
    deals_per_step: int = 32,
    n_worlds: int = 32,
    n_mc_worlds: int = 16,
    human_opp_frac: float = 0.35,
    moon_deal_frac: float = 0.15,
    moon_loss_weight: float = 2.5,
    distill_steps: int = 2000,
    lr: float = 4e-4,
    human_bundle_path: str = "",
    warm_start_ihbn: str = "",
    play_gm_ihbn: str = "/app/models/play.ihbn",
    human_play_ihbn: str = "",
    seed: int = 2026,
) -> dict[str, Any]:
    """Single-GPU (1xH100) PassV5 trainer + INT8 ARCH_ID_PASS_V4 student distillation.

    Uses neural GM `PlayNetGPU` (`play.ihbn`) + PlayOK GM human-clone rollouts across `W_mc=16`
    CRN worlds with adaptive OLS control variate, Empirical-Bayes shrinkage, shipped GM pass
    anchors, natural 15% moon-hand stratification, and 2.5x moon-event loss weighting.
    """
    import torch

    vol.reload()
    sys.path.insert(0, "/app/ml")

    _, _, _, _, resolved_human_play, resolved_bundle = _preflight_and_resolve_vol_assets(
        "", "", "", "", human_play_ihbn, human_bundle_path
    )
    eff_human_play = human_play_ihbn
    if not eff_human_play:
        for cand in (
            "/vol/data/human_meta_play_gm1850.ihbn",
            "/vol/data/human_meta_play_gm1700.ihbn",
            resolved_human_play,
        ):
            if cand and Path(cand).is_file():
                eff_human_play = cand
                break

    from train_pass_v5 import PassV5TrainConfig, train_pass_v5

    out_dir = Path("/vol/runs") / run_name
    cfg = PassV5TrainConfig(
        steps=int(steps),
        deals_per_step=int(deals_per_step),
        n_worlds=int(n_worlds),
        n_mc_worlds=int(n_mc_worlds),
        human_opp_frac=float(human_opp_frac),
        moon_deal_frac=float(moon_deal_frac),
        moon_loss_weight=float(moon_loss_weight),
        distill_steps=int(distill_steps),
        lr=float(lr),
        seed=int(seed),
    )
    summary = train_pass_v5(
        cfg,
        v4c_ckpt=teacher_v4_ckpt,
        human_bundle_path=resolved_bundle or "/vol/data/human_play_v4_bundle.pt",
        warm_start_ihbn=warm_start_ihbn or "/app/models/pass.ihbn",
        play_gm_ihbn=play_gm_ihbn or "/app/models/play.ihbn",
        human_play_ihbn=eff_human_play or None,
        out_dir=out_dir,
        out_ihbn=out_dir / "pass_v5.ihbn",
        smoke=False,
        device=torch.device("cuda"),
    )
    vol.commit()
    return summary


@app.function(
    image=image,
    gpu="H100",
    timeout=1800,
    volumes={"/vol": vol},
)
def run_gm_clone_refresh(
    run_name: str = "v14_gm_clones",
    min_elo: int = 1700,
    elite_min_elo: int = 1850,
    train_elo_zoo: bool = True,
    steps: int = 600,
    batch_size: int = 512,
    lr: float = 1e-4,
    ema_decay: float = 0.99,
    playok_jsonl: str = "",
    spectated_jsonl: str = "",
    locked_val_uids_json: str = "",
    publish_to_vol_data: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Zero-leakage GM1700 + Elite GM1850 + 3-Clone Elo Zoo refresh on Modal 1xH100."""
    import shutil

    vol.reload()
    sys.path.insert(0, "/app/ml")

    resolved_jsonl, _, resolved_locked_val, _, _, resolved_bundle = _preflight_and_resolve_vol_assets(
        playok_jsonl, "", locked_val_uids_json, "", "", ""
    )

    inputs: list[Path] = []
    for cand in (
        spectated_jsonl,
        "/vol/data/playok_spectated_hands.jsonl",
        resolved_jsonl,
        "/vol/data/live_hands_all.jsonl",
        "/vol/data/live_hands.jsonl",
    ):
        if cand and Path(cand).is_file():
            p = Path(cand)
            if p.resolve() not in {x.resolve() for x in inputs}:
                inputs.append(p)
    if not inputs:
        raise FileNotFoundError("run_gm_clone_refresh: no PlayOK JSONL inputs found on /vol/data")

    val_manifest = resolved_locked_val or "/vol/data/locked_playok_val_uids.json"
    out_dir = Path("/vol/runs") / f"{run_name}_gm{min_elo}"
    extra_elos = (int(elite_min_elo),) if int(elite_min_elo) > 0 and int(elite_min_elo) != int(min_elo) else ()

    from human_meta import refresh_gm_human_clones

    summary = refresh_gm_human_clones(
        input_paths=inputs,
        val_manifest_path=val_manifest,
        val_source_path=resolved_jsonl or None,
        init_play_path="/app/models/play.ihbn",
        out_dir=out_dir,
        min_elo=min_elo,
        extra_gm_min_elos=extra_elos,
        train_elo_zoo=train_elo_zoo,
        steps=steps,
        batch_size=batch_size,
        lr=lr,
        ema_decay=ema_decay,
        cd_symmetry_aug=True,
        calibrate_temp=True,
        fallback_pass_bundle_path=resolved_bundle or None,
        device_str="cuda",
        seed=seed,
    )

    if publish_to_vol_data:
        tag = f"gm{int(min_elo)}" if int(min_elo) > 0 else "all"
        pub_play = Path(f"/vol/data/human_meta_play_{tag}.ihbn")
        pub_bundle = Path(f"/vol/data/human_play_{tag}_bundle.pt")
        pub_play.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(summary["artifacts"]["human_play_ihbn"], pub_play)
        shutil.copy2(summary["artifacts"]["human_bundle_pt"], pub_bundle)
        pub_extra: list[str] = []
        extra_pub_map: dict[str, str] = {}
        extra_raw = summary["artifacts"].get("extra_gm_play_ihbns", {})
        extra_paths = list(extra_raw.values()) if isinstance(extra_raw, dict) else list(extra_raw)
        for ep in extra_paths:
            ep_p = Path(ep)
            dst = Path("/vol/data") / ep_p.name
            shutil.copy2(ep_p, dst)
            pub_extra.append(str(dst))
            extra_pub_map[ep_p.stem] = str(dst)
        pub_zoo: list[str] = []
        for zp in summary["artifacts"].get("elo_zoo_play_ihbns", []):
            zp_p = Path(zp)
            dst = Path("/vol/data") / zp_p.name
            shutil.copy2(zp_p, dst)
            pub_zoo.append(str(dst))
        summary["published"] = {
            "human_play_ihbn": str(pub_play),
            "human_bundle_pt": str(pub_bundle),
        }
        if pub_extra:
            summary["published"]["extra_gm_play_ihbns"] = pub_extra
            for k_stem, v_path in extra_pub_map.items():
                summary["published"][k_stem] = v_path
        if pub_zoo:
            summary["published"]["elo_zoo_play_ihbns"] = pub_zoo
            summary["published"]["human_play_paths"] = ",".join(pub_zoo)
        print(
            f"[modal_gm_refresh] published GM clones -> {pub_play} & {pub_bundle}"
            + (f" + {len(pub_extra)} elite GM clones ({', '.join(pub_extra)})" if pub_extra else "")
            + (f" + {len(pub_zoo)} Elo zoo clones" if pub_zoo else ""),
            flush=True,
        )

    vol.commit()
    return summary


@app.function(
    image=image_blackwell,
    gpu="B200",
    timeout=1800,
    volumes={"/vol": vol},
)
def bench_b200_smoke(
    steps_384: int = 72,
    steps_512: int = 48,
    steps_v13: int = 96,
    batch_games: int = 4096,
    minibatch_size: int = 4096,
    steps_per_rollout: int = 24,
    fp8_recipe: str = "rowwise",
    run_prefix: str = "v13_b200_smoke",
    seed: int = 42,
) -> dict[str, Any]:
    """Single-container 1xB200 Blackwell smoke, roofline benchmark & v13 League e2e test (~4-5 min, ~$0.50).

    Tests:
      1. V4C D=384 BF16 sync (MB=4096, FlashAttention active)
      2. V4C D=384 BF16 --async-rollout (MB=4096, FlashAttention active)
      3. V4C D=384 FP8 (rowwise) --async-rollout (MB=4096, FlashAttention active)
      4. V4C D=384 FP8 (tensorwise) --async-rollout (MB=4096, FlashAttention active)
      5. V4C D=384 FP8 (rowwise) --async-rollout (MB=8192, Inductor math_sdp fallback probe)
      6. V4C D=512 FP8 (rowwise) --async-rollout (flagship width probe, MB=4096)
      7. V4C D=384 FP8 --async-rollout + FULL v13 GPU League (human zoo 1v3+2v2, PFSP, multi-step R-NaD,
         TD(lambda)+MC value, trick-stratified adv, AuxHandValueHeads)
    Also persists `/vol/.cache/{inductor,triton}_cu128` for fast future 8xB200 cold starts.
    """
    import gc
    import traceback

    vol.reload()
    _ensure_compiler_cache_dirs()
    import torch
    sys.path.insert(0, "/app/ml")

    try:
        import torchao  # type: ignore[import-not-found]
        torchao_ver = str(getattr(torchao, "__version__", "installed"))
    except Exception as exc:
        torchao_ver = f"unavailable:{exc}"

    gpu_name = str(torch.cuda.get_device_name(0)) if torch.cuda.is_available() else "cpu"
    cap = torch.cuda.get_device_capability(0) if torch.cuda.is_available() else (0, 0)
    total_vram_gb = (
        float(torch.cuda.get_device_properties(0).total_memory) / (1024 ** 3)
        if torch.cuda.is_available()
        else 0.0
    )
    env_info = {
        "gpu_name": gpu_name,
        "sm": f"sm_{cap[0]}{cap[1]}",
        "total_vram_gb": round(total_vram_gb, 1),
        "torch": str(torch.__version__),
        "cuda": str(torch.version.cuda),
        "cudnn": int(torch.backends.cudnn.version() or 0),
        "torchao": torchao_ver,
    }
    print(f"[b200_smoke] ENV: {json.dumps(env_info)}", flush=True)

    (
        resolved_jsonl,
        resolved_human_train,
        resolved_locked_val,
        resolved_self_pass,
        resolved_human_play,
        resolved_bundle,
    ) = _preflight_and_resolve_vol_assets("", "", "", "", "", "")

    from v12_online_train import V12Config, run_v12_online_training

    arms = [
        ("v4c_d384_bf16_sync", 384, 6, steps_384, minibatch_size, False, fp8_recipe, False, False),
        ("v4c_d384_bf16_async", 384, 6, steps_384, minibatch_size, False, fp8_recipe, True, False),
        (f"v4c_d384_fp8_{fp8_recipe}_async", 384, 6, steps_384, minibatch_size, True, fp8_recipe, True, False),
        ("v4c_d384_fp8_tensorwise_async", 384, 6, steps_384, minibatch_size, True, "tensorwise", True, False),
        (f"v4c_d384_fp8_{fp8_recipe}_mb8192_math", 384, 6, steps_512, 8192, True, fp8_recipe, True, False),
        (f"v4c_d512_fp8_{fp8_recipe}_async", 512, 8, steps_512, minibatch_size, True, fp8_recipe, True, False),
        (f"v13_league_v4c_d384_fp8_{fp8_recipe}_async", 384, 6, steps_v13, minibatch_size, True, fp8_recipe, True, True),
    ]
    results: dict[str, Any] = {"env": env_info, "arms": {}}

    for arm_name, d_m, n_h, n_steps, arm_mb, use_fp8, recipe, use_async, use_v13 in arms:
        print(
            f"\n[b200_smoke] === ARM: {arm_name} "
            f"(D={d_m} H={n_h} MB={arm_mb} steps={n_steps} fp8={use_fp8}({recipe}) async={use_async} v13={use_v13}) ===",
            flush=True,
        )
        gc.collect()
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            except Exception as exc:
                print(f"[b200_smoke] ABORTING remaining arms (CUDA context poisoned): {exc}", flush=True)
                results["arms"][arm_name] = {"ok": False, "error": f"cuda_context_poisoned: {exc}"}
                break
            try:
                torch._dynamo.reset()
            except Exception:
                pass
        v13_kw = _resolve_v13_league_params(
            v13_league=use_v13,
            human_zoo_frac=0.0,
            human_zoo_mixed_frac=0.30,
            human_play_paths="",
            human_pass_paths="",
            pfsp_beta=0.0,
            multistep_rnad_eta=0.0,
            value_target_mode="mc",
            value_mc_blend=0.50,
            trick_stratified_adv=False,
            w_aux_hand_pts=0.0,
            w_aux_moon_brier=0.0,
        )
        cfg = V12Config(
            arch="v4c",
            arch_kwargs={"d_model": d_m, "n_heads": n_h},
            fp8_linear=use_fp8,
            fp8_recipe=recipe,
            async_rollout=use_async,
            auto_scale_lr=True,
            compile_train=True,
            compile_env=True,
            total_steps=n_steps,
            batch_games=batch_games,
            minibatch_size=arm_mb,
            steps_per_rollout=steps_per_rollout,
            human_zoo_frac=v13_kw["human_zoo_frac"],
            human_zoo_mixed_frac=v13_kw["human_zoo_mixed_frac"],
            pfsp_beta=v13_kw["pfsp_beta"],
            multistep_rnad_eta=v13_kw["multistep_rnad_eta"],
            value_target_mode=v13_kw["value_target_mode"],
            value_mc_blend=v13_kw["value_mc_blend"],
            trick_stratified_adv=v13_kw["trick_stratified_adv"],
            w_aux_hand_pts=v13_kw["w_aux_hand_pts"],
            w_aux_moon_brier=v13_kw["w_aux_moon_brier"],
            exact_dp_every=32,
            exact_dp_rows=16,
            eval_every=n_steps,
            ckpt_every=n_steps,
            log_every=max(12, n_steps // 4),
            league_snapshot_every=max(12, n_steps // 4) if use_v13 else max(12, n_steps // 2),
            profile_steady=True,
            resume="never",
            max_wall_minutes=15.0,
            models_dir="/app/models",
            core_dir="/app/src/core",
            playok_jsonl=resolved_jsonl,
            human_train_jsonl=resolved_human_train,
            locked_val_uids_json=resolved_locked_val,
            self_play_pass_ckpt=resolved_self_pass,
            human_play_path=resolved_human_play,
            human_bundle_path=resolved_bundle,
            out_dir=f"/vol/runs/{run_prefix}_{arm_name}",
            seed=seed,
        )
        try:
            summ = run_v12_online_training(cfg, commit_fn=None)
            tp = summ["throughput"]
            tflops_achieved = (tp["train_pos_per_sec"] * summ["arch_meta"]["train_mflops"]) / 1e6
            results["arms"][arm_name] = {
                "ok": True,
                "minibatch_size": arm_mb,
                "sdpa": summ.get("sdpa"),
                "params": summ["arch_meta"]["params"],
                "train_mflops": round(summ["arch_meta"]["train_mflops"], 1),
                "fp8": summ["fp8"],
                "v13_league": summ.get("v13_league"),
                "wall_sec": summ["wall_sec"],
                "hands_per_sec": tp["hands_per_sec"],
                "train_pos_per_sec": tp["train_pos_per_sec"],
                "achieved_tflops": round(tflops_achieved, 1),
                "bf16_mfu_pct": tp["bf16_mfu_pct"],
                "fp8_mfu_pct": tp["fp8_mfu_pct"],
                "peak_vram_gb": tp["peak_vram_gb"],
                "mean_rollout_wait_ms": tp["mean_rollout_wait_ms"],
                "nan_steps": tp["nan_steps"],
                "profile": summ["profile"],
                "eval_last": summ["eval_history"][-1] if summ.get("eval_history") else None,
            }
            print(f"[b200_smoke] RESULT {arm_name}: {json.dumps(results['arms'][arm_name])}", flush=True)
        except Exception as exc:
            tb_s = traceback.format_exc()
            print(f"[b200_smoke] FAILED {arm_name}: {exc}\n{tb_s}", flush=True)
            results["arms"][arm_name] = {"ok": False, "error": str(exc), "traceback": tb_s[-2000:]}

    clean_results = json.loads(json.dumps(results, default=str))
    out_json = Path(f"/vol/runs/{run_prefix}_report.json")
    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(clean_results, indent=2), encoding="utf-8")
    vol.commit()
    return clean_results


@app.function(
    image=image_blackwell,
    gpu="B200",
    timeout=300,
    volumes={"/vol": vol},
)
def diag_b200(seed: int = 42) -> dict[str, Any]:
    """15-second standalone V4C backward micro-bisector on 1xB200 across all SDPA backends."""
    vol.reload()
    _ensure_compiler_cache_dirs()

    probe_code = """
import json, os, sys, time, torch
sys.path.insert(0, "/app/ml")
from arch_v4_transformer import V4TeacherInputs
from v12_online_train import build_v12_model

mode = os.environ["PROBE_MODE"]
B = int(os.environ.get("PROBE_B", "4096"))
do_compile = bool(int(os.environ.get("PROBE_COMPILE", "0")))
detect_anom = bool(int(os.environ.get("PROBE_ANOM", "0")))
steps = int(os.environ.get("PROBE_STEPS", "5"))

torch.backends.cuda.enable_cudnn_sdp(mode == "cudnn")
torch.backends.cuda.enable_flash_sdp(mode in ("flash_mem", "flash_only"))
torch.backends.cuda.enable_mem_efficient_sdp(mode in ("flash_mem", "mem_only"))
torch.backends.cuda.enable_math_sdp(True)

print(f"[probe] mode={mode} B={B} compile={do_compile} anom={detect_anom} "
      f"cudnn={torch.backends.cuda.cudnn_sdp_enabled()} "
      f"flash={torch.backends.cuda.flash_sdp_enabled()} "
      f"mem={torch.backends.cuda.mem_efficient_sdp_enabled()} "
      f"math={torch.backends.cuda.math_sdp_enabled()}", flush=True)

torch.manual_seed(42)
device = torch.device("cuda")
model, _ = build_v12_model("v4c", d_model=384, n_heads=6, dropout=0.08)
model = model.to(device).train()
opt = torch.optim.AdamW(model.parameters(), lr=4e-4, fused=True)
run_m = torch.compile(model, dynamic=False) if do_compile else model

def make_inp(B):
    return V4TeacherInputs(
        card_bin=torch.randint(0, 2, (B, 52, 7), device=device, dtype=torch.float32),
        domain_mask=torch.ones((B, 52, 3), device=device, dtype=torch.bool),
        card_played_actor=torch.randint(0, 5, (B, 52), device=device, dtype=torch.long),
        card_played_trick=torch.randint(0, 14, (B, 52), device=device, dtype=torch.long),
        card_played_pos=torch.randint(0, 5, (B, 52), device=device, dtype=torch.long),
        hist_card=torch.randint(0, 53, (B, 52), device=device, dtype=torch.long),
        hist_actor=torch.randint(0, 5, (B, 52), device=device, dtype=torch.long),
        hist_trick=torch.randint(0, 14, (B, 52), device=device, dtype=torch.long),
        hist_pos=torch.randint(0, 5, (B, 52), device=device, dtype=torch.long),
        hist_flags=torch.zeros((B, 52, 4), device=device, dtype=torch.float32),
        hist_valid=torch.ones((B, 52), device=device, dtype=torch.bool),
        global_feats=torch.randn((B, 66), device=device, dtype=torch.float32),
        score_ctx=torch.randn((B, 16), device=device, dtype=torch.float32),
        legal_mask=torch.ones((B, 52), device=device, dtype=torch.bool),
        tactical_24=torch.randn((B, 52, 24), device=device, dtype=torch.float32),
        base_u=torch.full((B, 4), 0.25, device=device, dtype=torch.float32),
    )

inp = make_inp(B)
if detect_anom:
    torch.autograd.set_detect_anomaly(True)

t0 = time.perf_counter()
for s in range(1, steps + 1):
    opt.zero_grad(set_to_none=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        out = run_m(inp, policy_only=False)
    loss = (
        out.policy_logits.float().square().mean()
        + out.belief_logits.float().square().mean()
        + out.value_logits.float().square().mean()
        + out.utility_pred.float().square().mean()
    )
    loss.backward()
    nan_grads = [n for n, p in model.named_parameters() if p.grad is not None and not torch.isfinite(p.grad).all()]
    gn = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
    opt.step()
    torch.cuda.synchronize()
    print(f"[probe] step={s} loss={loss.item():.4f} gn={gn:.4f} nan_grads={len(nan_grads)} first={nan_grads[:3]}", flush=True)
    if nan_grads or not torch.isfinite(loss):
        break
dt = time.perf_counter() - t0
print("PROBE_JSON=" + json.dumps({"mode": mode, "B": B, "compile": do_compile, "ok": (len(nan_grads) == 0 and bool(torch.isfinite(loss))), "nan_grads": nan_grads[:5], "sec": round(dt, 2)}), flush=True)
"""

    def _run_probe(name: str, extra: dict[str, str], timeout_s: int = 90) -> dict[str, Any]:
        env = dict(os.environ)
        env["CUDA_LAUNCH_BLOCKING"] = "1"
        env.pop("PYTORCH_CUDA_ALLOC_CONF", None)
        env.update(extra)
        print(f"\n[diag_b200] === PROBE {name} {extra} ===", flush=True)
        proc = subprocess.Popen(
            [sys.executable, "-u", "-c", probe_code],
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        lines: list[str] = []
        assert proc.stdout is not None
        for ln in proc.stdout:
            print(f"[{name}] {ln}", end="", flush=True)
            lines.append(ln)
        rc = proc.wait(timeout=timeout_s)
        parsed = None
        for ln in lines:
            if ln.startswith("PROBE_JSON="):
                parsed = json.loads(ln.split("=", 1)[1])
        return {"rc": rc, "parsed": parsed, "tail": "".join(lines)[-1000:]}

    results: dict[str, Any] = {}
    for name, extra in [
        ("eager_mem_only_B4096", {"PROBE_MODE": "mem_only", "PROBE_B": "4096", "PROBE_COMPILE": "0", "PROBE_STEPS": "3"}),
        ("eager_mem_only_B8192", {"PROBE_MODE": "mem_only", "PROBE_B": "8192", "PROBE_COMPILE": "0", "PROBE_STEPS": "3"}),
        ("eager_flash_mem_B4096", {"PROBE_MODE": "flash_mem", "PROBE_B": "4096", "PROBE_COMPILE": "0", "PROBE_STEPS": "3"}),
        ("compiled_mem_only_B4096", {"PROBE_MODE": "mem_only", "PROBE_B": "4096", "PROBE_COMPILE": "1", "PROBE_STEPS": "8", "CUDA_LAUNCH_BLOCKING": "0"}),
        ("compiled_mem_only_B8192", {"PROBE_MODE": "mem_only", "PROBE_B": "8192", "PROBE_COMPILE": "1", "PROBE_STEPS": "8", "CUDA_LAUNCH_BLOCKING": "0"}),
    ]:
        results[name] = _run_probe(name, extra, timeout_s=150)

    vol.commit()
    return json.loads(json.dumps(results, default=str))


@app.local_entrypoint()
def main(
    arch: str = "v4c",
    d_model: int = 0,
    n_heads: int = 0,
    run_name: str = "v12_online_v4c",
    steps: int = 300,
    batch_games: int = 2048,
    minibatch_size: int = 4096,
    steps_per_rollout: int = 24,
    lr: float = 4e-4,
    lr_min: float = 3e-5,
    warmup_steps: int = 50,
    auto_scale_lr: bool = False,
    weight_decay: float = 3e-2,
    frac_self: float = 0.25,
    frac_league: float = 0.15,
    frac_human: float = 0.45,
    frac_heur: float = 0.15,
    v13_league: bool = False,
    search_calibrated: bool = False,
    human_zoo_frac: float = 0.0,
    human_zoo_mixed_frac: float = 0.30,
    human_play_paths: str = "",
    human_pass_paths: str = "",
    pfsp_beta: float = 0.0,
    multistep_rnad_eta: float = 0.0,
    value_target_mode: str = "mc",
    value_mc_blend: float = 0.50,
    trick_stratified_adv: bool = False,
    w_aux_hand_pts: float = 0.0,
    w_aux_moon_brier: float = 0.0,
    dropout: float = 0.08,
    belief_logit_l2: float = 1e-4,
    real_playok_frac: float = -1.0,
    w_ppo: float = -1.0,
    w_entropy: float = -1.0,
    w_anchor_policy_kl: float = -1.0,
    anchor_policy_temp: float = 1.0,
    moon_threat_weight: float = 2.0,
    w_rnad_kl: float = -1.0,
    w_distill_start: float = -1.0,
    w_distill_end: float = -1.0,
    exact_dp_every: int = 64,
    exact_dp_rows: int = 32,
    eval_every: int = 100,
    ckpt_every: int = 200,
    log_every: int = 25,
    gpu: str = "H100",
    gpu_spec: str = "",
    no_compile: bool = False,
    no_compile_env: bool = False,
    fp8_linear: bool = False,
    fp8_recipe: str = "rowwise",
    async_rollout: bool = False,
    no_cd_sym: bool = False,
    no_profile: bool = False,
    resume: str = "auto",
    warm_start_ckpt: str = "",
    max_wall_minutes: float = 0.0,
    playok_jsonl: str = "",
    spectated_jsonl: str = "",
    human_train_jsonl: str = "",
    locked_val_uids_json: str = "",
    self_play_pass_ckpt: str = "",
    human_play_path: str = "",
    human_bundle_path: str = "",
    refresh_gm_clones: bool = False,
    refresh_only: bool = False,
    gm_min_elo: int = 1700,
    gm_elite_min_elo: int = 1850,
    gm_steps: int = 600,
    export_mode: str = "none",
    export_steps: int = 0,
    export_only: bool = False,
    bench_b200: bool = False,
    diag_b200_flag: bool = False,
    teacher_ckpt: str = "",
    seed: int = 42,
):
    if diag_b200_flag:
        res = diag_b200.remote(seed=seed)
        print(json.dumps(res, indent=2, default=str))
        return

    if bench_b200:
        res = bench_b200_smoke.remote(
            batch_games=batch_games if batch_games >= 4096 else 4096,
            minibatch_size=minibatch_size,
            steps_per_rollout=steps_per_rollout,
            fp8_recipe=fp8_recipe,
            run_prefix=run_name if run_name != "v12_online_v4c" else "v13_b200_smoke",
            seed=seed,
        )
        print(json.dumps(res, indent=2, default=str))
        return

    if refresh_gm_clones:
        gm_res = run_gm_clone_refresh.remote(
            run_name=run_name,
            min_elo=gm_min_elo,
            elite_min_elo=gm_elite_min_elo,
            steps=gm_steps,
            playok_jsonl=playok_jsonl,
            spectated_jsonl=spectated_jsonl,
            locked_val_uids_json=locked_val_uids_json,
            publish_to_vol_data=True,
            seed=seed,
        )
        print(json.dumps(gm_res, indent=2, default=str))
        if refresh_only:
            return
        pub = gm_res.get("published") or gm_res.get("artifacts") or {}
        if not human_play_path and pub.get("human_play_ihbn"):
            human_play_path = str(pub["human_play_ihbn"])
        if not human_bundle_path and pub.get("human_bundle_pt"):
            human_bundle_path = str(pub["human_bundle_pt"])

    effective_gpu = _normalize_gpu_spec(gpu_spec or gpu)
    if export_only:
        ckpt = teacher_ckpt or f"/vol/runs/{run_name}/best_v12.pt"
        if _is_blackwell_gpu(effective_gpu):
            print(
                f"[modal_v12] --export-only requested gpu={effective_gpu}; routing export to 1xH100 "
                "(export uses the Hopper torch==2.6.0 image and needs <5 min on 1xH100)",
                flush=True,
            )
            export_gpu = "H100"
        else:
            export_gpu = effective_gpu
        fn = run_v12_export.with_options(gpu=export_gpu) if export_gpu != "H100" else run_v12_export
        res = fn.remote(
            teacher_ckpt=ckpt,
            run_name=run_name,
            arch_override="",
            mode=export_mode if export_mode != "none" else "both",
            steps=export_steps if export_steps > 0 else 300,
            minibatch_size=min(1024, minibatch_size),
            playok_jsonl=playok_jsonl,
            human_play_path=human_play_path,
            seed=seed,
        )
        print(json.dumps(res, indent=2, default=str))
        return

    target_name, norm_gpu, nproc, is_bw, default_wall_min = _resolve_modal_target(effective_gpu)
    eff_wall_min = max_wall_minutes if max_wall_minutes > 0.0 else default_wall_min
    fn_map = {
        "run_v12_single": (run_v12_single, "H100"),
        "run_v12_single_b200": (run_v12_single_b200, "B200"),
        "run_v12_ddp": (run_v12_ddp, "H100:4"),
        "run_v12_ddp_h200_8": (run_v12_ddp_h200_8, "H200:8"),
        "run_v12_ddp_b200_8": (run_v12_ddp_b200_8, "B200:8"),
    }
    base_fn, native_gpu = fn_map[target_name]
    fn = base_fn if norm_gpu == native_gpu else base_fn.with_options(gpu=norm_gpu)
    opt_real_playok = None if real_playok_frac < 0.0 else real_playok_frac
    opt_w_ppo = None if w_ppo < 0.0 else w_ppo
    opt_w_entropy = None if w_entropy < 0.0 else w_entropy
    opt_w_anchor = None if w_anchor_policy_kl < 0.0 else w_anchor_policy_kl
    opt_w_rnad = None if w_rnad_kl < 0.0 else w_rnad_kl
    opt_w_distill_s = None if w_distill_start < 0.0 else w_distill_start
    opt_w_distill_e = None if w_distill_end < 0.0 else w_distill_end
    print(
        f"[modal_v12] dispatch | gpu={norm_gpu} nproc={nproc} image={'blackwell_cu128' if is_bw else 'hopper_cu124'} "
        f"fn={target_name} wall_min={eff_wall_min:.1f} fp8={fp8_linear}({fp8_recipe}) async_rollout={async_rollout} "
        f"v13_league={v13_league} search_calibrated={search_calibrated} auto_scale_lr={auto_scale_lr}",
        flush=True,
    )

    if nproc > 1:
        res = fn.remote(
            nproc=nproc,
            arch=arch,
            d_model=d_model,
            n_heads=n_heads,
            run_name=run_name,
            total_steps=steps,
            batch_games=batch_games,
            minibatch_size=minibatch_size,
            steps_per_rollout=steps_per_rollout,
            lr=lr,
            lr_min=lr_min,
            warmup_steps=warmup_steps,
            auto_scale_lr=auto_scale_lr,
            weight_decay=weight_decay,
            frac_self=frac_self,
            frac_league=frac_league,
            frac_human=frac_human,
            frac_heur=frac_heur,
            v13_league=v13_league,
            human_zoo_frac=human_zoo_frac,
            human_zoo_mixed_frac=human_zoo_mixed_frac,
            human_play_paths=human_play_paths,
            human_pass_paths=human_pass_paths,
            pfsp_beta=pfsp_beta,
            multistep_rnad_eta=multistep_rnad_eta,
            value_target_mode=value_target_mode,
            value_mc_blend=value_mc_blend,
            trick_stratified_adv=trick_stratified_adv,
            w_aux_hand_pts=w_aux_hand_pts,
            w_aux_moon_brier=w_aux_moon_brier,
            dropout=dropout,
            belief_logit_l2=belief_logit_l2,
            real_playok_frac=0.01 if opt_real_playok is None else opt_real_playok,
            w_ppo=0.50 if opt_w_ppo is None else opt_w_ppo,
            moon_threat_weight=moon_threat_weight,
            w_rnad_kl=0.10 if opt_w_rnad is None else opt_w_rnad,
            w_distill_start=0.50 if opt_w_distill_s is None else opt_w_distill_s,
            w_distill_end=0.05 if opt_w_distill_e is None else opt_w_distill_e,
            exact_dp_every=exact_dp_every,
            exact_dp_rows=exact_dp_rows,
            eval_every=eval_every,
            ckpt_every=ckpt_every,
            log_every=log_every,
            compile_train=not no_compile,
            compile_env=not no_compile_env,
            fp8_linear=fp8_linear,
            fp8_recipe=fp8_recipe,
            async_rollout=async_rollout,
            cd_symmetry_aug=not no_cd_sym,
            profile_steady=not no_profile,
            resume=resume,
            max_wall_minutes=eff_wall_min,
            playok_jsonl=playok_jsonl,
            human_train_jsonl=human_train_jsonl,
            locked_val_uids_json=locked_val_uids_json,
            self_play_pass_ckpt=self_play_pass_ckpt,
            human_play_path=human_play_path,
            human_bundle_path=human_bundle_path,
            export_mode="none",
            export_steps=0,
            seed=seed,
        )
        if export_mode in ("v3", "v4", "both") and export_steps > 0:
            ckpt = f"/vol/runs/{run_name}/best_v12.pt"
            print(f"[modal_v12] launching separate 1xH100 export for {ckpt}", flush=True)
            res["export"] = run_v12_export.remote(
                teacher_ckpt=ckpt,
                run_name=run_name,
                arch_override="",
                mode=export_mode,
                steps=export_steps,
                minibatch_size=min(1024, minibatch_size),
                playok_jsonl=playok_jsonl,
                human_play_path=human_play_path,
                seed=seed + 100,
            )
    else:
        res = fn.remote(
            arch=arch,
            d_model=d_model,
            n_heads=n_heads,
            run_name=run_name,
            total_steps=steps,
            batch_games=batch_games,
            minibatch_size=minibatch_size,
            steps_per_rollout=steps_per_rollout,
            lr=lr,
            lr_min=lr_min,
            warmup_steps=warmup_steps,
            auto_scale_lr=auto_scale_lr,
            weight_decay=weight_decay,
            frac_self=frac_self,
            frac_league=frac_league,
            frac_human=frac_human,
            frac_heur=frac_heur,
            v13_league=v13_league,
            search_calibrated=search_calibrated,
            human_zoo_frac=human_zoo_frac,
            human_zoo_mixed_frac=human_zoo_mixed_frac,
            human_play_paths=human_play_paths,
            human_pass_paths=human_pass_paths,
            pfsp_beta=pfsp_beta,
            multistep_rnad_eta=multistep_rnad_eta,
            value_target_mode=value_target_mode,
            value_mc_blend=value_mc_blend,
            trick_stratified_adv=trick_stratified_adv,
            w_aux_hand_pts=w_aux_hand_pts,
            w_aux_moon_brier=w_aux_moon_brier,
            dropout=dropout,
            belief_logit_l2=belief_logit_l2,
            real_playok_frac=opt_real_playok,
            w_ppo=opt_w_ppo,
            w_entropy=opt_w_entropy,
            w_anchor_policy_kl=opt_w_anchor,
            anchor_policy_temp=anchor_policy_temp,
            moon_threat_weight=moon_threat_weight,
            w_rnad_kl=opt_w_rnad,
            w_distill_start=opt_w_distill_s,
            w_distill_end=opt_w_distill_e,
            exact_dp_every=exact_dp_every,
            exact_dp_rows=exact_dp_rows,
            eval_every=eval_every,
            ckpt_every=ckpt_every,
            log_every=log_every,
            compile_train=not no_compile,
            compile_env=not no_compile_env,
            fp8_linear=fp8_linear,
            fp8_recipe=fp8_recipe,
            async_rollout=async_rollout,
            cd_symmetry_aug=not no_cd_sym,
            profile_steady=not no_profile,
            resume=resume,
            warm_start_ckpt=warm_start_ckpt,
            max_wall_minutes=eff_wall_min,
            playok_jsonl=playok_jsonl,
            human_train_jsonl=human_train_jsonl,
            locked_val_uids_json=locked_val_uids_json,
            self_play_pass_ckpt=self_play_pass_ckpt,
            human_play_path=human_play_path,
            human_bundle_path=human_bundle_path,
            export_mode=export_mode,
            export_steps=export_steps,
            seed=seed,
        )

    print(json.dumps(res, indent=2, default=str))
