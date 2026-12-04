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
        cd_symmetry_aug=cd_symmetry_aug,
        profile_steady=profile_steady,
        resume=resume,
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
    dropout: float,
    belief_logit_l2: float,
    real_playok_frac: float,
    w_ppo: float,
    moon_threat_weight: float,
    w_rnad_kl: float,
    w_distill_start: float,
    w_distill_end: float,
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
        "--real-playok-frac", str(real_playok_frac),
        "--w-ppo", str(w_ppo),
        "--moon-threat-weight", str(moon_threat_weight),
        "--w-rnad-kl", str(w_rnad_kl),
        "--w-distill-start", str(w_distill_start),
        "--w-distill-end", str(w_distill_end),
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
    steps: int = 300,
    rollout_games: int = 512,
    minibatch_size: int = 1024,
    lr: float = 3e-4,
    playok_jsonl: str = "",
    human_play_path: str = "",
    seed: int = 42,
) -> dict[str, Any]:
    vol.reload()
    sys.path.insert(0, "/app/ml")

    resolved_jsonl, _, _, _, resolved_human_play, _ = _preflight_and_resolve_vol_assets(
        playok_jsonl, "", "", "", human_play_path, ""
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
        human_play_path=resolved_human_play,
        device_str="cuda",
        seed=seed,
    )
    vol.commit()
    return summary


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
    max_wall_minutes: float = 0.0,
    playok_jsonl: str = "",
    human_train_jsonl: str = "",
    locked_val_uids_json: str = "",
    self_play_pass_ckpt: str = "",
    human_play_path: str = "",
    human_bundle_path: str = "",
    export_mode: str = "none",
    export_steps: int = 0,
    export_only: bool = False,
    teacher_ckpt: str = "",
    seed: int = 42,
):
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
    print(
        f"[modal_v12] dispatch | gpu={norm_gpu} nproc={nproc} image={'blackwell_cu128' if is_bw else 'hopper_cu124'} "
        f"fn={target_name} wall_min={eff_wall_min:.1f} fp8={fp8_linear}({fp8_recipe}) async_rollout={async_rollout} "
        f"auto_scale_lr={auto_scale_lr}",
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
            export_mode=export_mode,
            export_steps=export_steps,
            seed=seed,
        )

    print(json.dumps(res, indent=2, default=str))
