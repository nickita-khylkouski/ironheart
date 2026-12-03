"""Modal single-H100 launcher for IronHeart v6 GPU self-play & RL training.

Usage (from MacBook where Modal CLI is configured, ONLY AFTER local verification & review):
    /Users/nickita/cz-integrate/.venv/bin/modal run ml/modal_h100.py \
        --arch v2 --iters 600 --batch-games 8192 --warm-start --max-wall-minutes 35

Retrieving trained .ihbn models from the dedicated `ironheart-v6-gpu` Modal Volume:
    /Users/nickita/cz-integrate/.venv/bin/modal volume get ironheart-v6-gpu /runs/<run_name> ./models_v6/
"""
from __future__ import annotations

import os
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent

app = modal.App("ironheart-v6-h100")

vol = modal.Volume.from_name("ironheart-v6-gpu", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.5.0",
        "numpy>=1.26.0",
    )
    .add_local_dir(str(REPO_ROOT / "ml"), remote_path="/app/ml", ignore=[".venv", "__pycache__", "data", "checkpoints"])
    .add_local_file(
        str(REPO_ROOT / "src" / "core" / "utility_table.bin"),
        remote_path="/app/src/core/utility_table.bin",
    )
    .add_local_file(
        str(REPO_ROOT / "src" / "core" / "utility_table_pairwise.bin"),
        remote_path="/app/src/core/utility_table_pairwise.bin",
    )
    .add_local_dir(str(REPO_ROOT / "models"), remote_path="/app/models")
)


@app.function(
    image=image,
    gpu="H100",
    timeout=3600,
    volumes={"/vol": vol},
)
def train_h100(
    run_name: str = "v6_playok75",
    arch: str = "v2",
    iters: int = 600,
    batch_games: int = 8192,
    minibatch_size: int = 32768,
    ppo_epochs: int = 2,
    lr_play: float = 2.5e-4,
    lr_oracle: float = 1e-3,
    lr_belief: float = 5e-4,
    lr_pass: float = 5e-4,
    rnad_eta: float = 0.03,
    pass_every: int = 5,
    pass_deals: int = 512,
    pass_candidates: int = 16,
    eval_every: int = 25,
    eval_games: int = 2048,
    warm_start: bool = True,
    max_wall_minutes: float = 40.0,
    seed: int = 42,
) -> dict:
    import sys
    import torch

    sys.path.insert(0, "/app/ml")
    import gpu_train

    print(
        f"[modal_h100] GPU={torch.cuda.get_device_name(0)} "
        f"VRAM={torch.cuda.get_device_properties(0).total_memory / 1e9:.1f}GB "
        f"torch={torch.__version__}",
        flush=True,
    )

    out_dir = f"/vol/runs/{run_name}"
    os.makedirs(out_dir, exist_ok=True)

    cfg = gpu_train.TrainConfig(
        arch=arch,
        rules_id=2,
        target_score=75,
        iters=iters,
        batch_games=batch_games,
        minibatch_size=minibatch_size,
        ppo_epochs=ppo_epochs,
        lr_play=lr_play,
        lr_oracle=lr_oracle,
        lr_belief=lr_belief,
        lr_pass=lr_pass,
        rnad_eta=rnad_eta,
        pass_every=pass_every,
        pass_deals=pass_deals,
        pass_candidates=pass_candidates,
        eval_every=eval_every,
        eval_games=eval_games,
        warm_start_dir="/app/models" if warm_start else "",
        out_dir=out_dir,
        compile_models=True,
        bf16=True,
        max_wall_minutes=max_wall_minutes,
        seed=seed,
    )
    summary = gpu_train.run_training(cfg, device_str="cuda")
    vol.commit()
    return {
        "run_name": run_name,
        "elapsed_sec": summary["elapsed_sec"],
        "best_delta_u_vs_base": summary["best_delta_u_vs_base"],
        "exported": summary["exported"],
    }


@app.local_entrypoint()
def main(
    run_name: str = "v6_playok75",
    arch: str = "v2",
    iters: int = 600,
    batch_games: int = 8192,
    minibatch_size: int = 32768,
    warm_start: bool = True,
    max_wall_minutes: float = 40.0,
    seed: int = 42,
):
    res = train_h100.remote(
        run_name=run_name,
        arch=arch,
        iters=iters,
        batch_games=batch_games,
        minibatch_size=minibatch_size,
        warm_start=warm_start,
        max_wall_minutes=max_wall_minutes,
        seed=seed,
    )
    print("H100 run complete:", res)
