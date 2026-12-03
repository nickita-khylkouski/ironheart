"""Launch from the repository root with `uvx --from modal modal run ml/modal_h100.py`.

Add `--smoke` for the five-minute preset. Both presets checkpoint to distinct
run directories on the ironheart-v7-gpu volume and resume from their latest checkpoint.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_LOCAL = REPO_ROOT / "models"

app = modal.App("ironheart-v7-h100")

vol = modal.Volume.from_name("ironheart-v7-gpu", create_if_missing=True)

# Modal 1.x caching best practices:
# 1. All build steps (apt_install, pip_install, env) precede add_local_* so code edits
#    mount at startup (copy=False) with ZERO image rebuild.
# 2. `build-essential` provides gcc/g++ required by Triton/TorchInductor on debian_slim.
# 3. Persistent Inductor/Triton caches on `/vol/.cache` cut resume cold-start from ~45s to <5s.
_base_image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("build-essential")
    .pip_install(
        "torch==2.6.0",
        "numpy==2.2.3",
    )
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
    .add_local_file(str(REPO_ROOT / "models_v6" / "play_best.ihbn"), remote_path="/app/anchors/v6.ihbn")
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


def _preflight_check(warm_start: bool) -> None:
    """Fail-fast verification of mounted `/app` assets before allocating GPU buffers."""
    for fname in ("utility_table.bin", "utility_table_pairwise.bin"):
        p = Path("/app/src/core") / fname
        if not p.is_file() or p.stat().st_size != 107_520:
            raise RuntimeError(
                f"Missing or corrupt utility table at {p} "
                f"(exists={p.exists()}, size={p.stat().st_size if p.exists() else 0}, expected=107520)"
            )
    if warm_start:
        mdir = Path("/app/models")
        if not mdir.is_dir():
            raise RuntimeError(f"warm_start=True but {mdir} is not mounted")
        for fname in ("play.ihbn", "pass.ihbn", "belief.ihbn"):
            p = mdir / fname
            if p.is_file():
                print(f"[modal_h100] preflight OK: {p} ({p.stat().st_size:,} bytes)", flush=True)
            else:
                raise FileNotFoundError(p)


@app.function(
    image=image,
    gpu="H100",
    timeout=5400,  # 90 min hard ceiling; keep max_wall_minutes <= 75 for clean shutdown+commit
    volumes={"/vol": vol},
    retries=modal.Retries(max_retries=2, initial_delay=5.0, backoff_coefficient=2.0),
)
def train_h100(
    v5_anchor: bytes,
    run_name: str = "v7_playok_wta",
    arch: str = "v3",
    iters: int = 3000,
    batch_games: int = 8192,
    minibatch_size: int = 32768,
    ppo_epochs: int = 1,
    lr_play: float = 5e-5,
    lr_oracle: float = 1e-3,
    lr_belief: float = 1e-4,
    lr_pass: float = 1e-4,
    rnad_eta: float = 0.03,
    oracle_warmup_iters: int = 5,
    search_every: int = 4,
    p_search: float = 0.035,
    search_worlds: int = 2,
    search_horizon: int = 4,
    search_coef: float = 0.15,
    use_sinkhorn_belief: bool = True,
    belief_eval_rows: int = 256,
    pass_every: int = 5,
    pass_deals: int = 128,
    pass_candidates: int = 16,
    eval_every: int = 25,
    eval_games: int = 2048,
    ckpt_every: int = 25,
    ckpt_minutes: float = 8.0,
    warm_start: bool = True,
    widen_mode: str = "block_zero",
    resume: str = "auto",
    compile_models: bool = True,
    bf16: bool = True,
    profile_only: bool = False,
    max_wall_minutes: float = 75.0,
    gate_every: int = 50,
    gate_games: int = 512,
    seed: int = 42,
) -> dict:
    import sys
    import torch

    vol.reload()
    os.makedirs("/vol/.cache/inductor", exist_ok=True)
    os.makedirs("/vol/.cache/triton", exist_ok=True)

    _preflight_check(warm_start=warm_start)

    sys.path.insert(0, "/app/ml")
    import gpu_train
    import hashlib

    if hashlib.sha256(v5_anchor).hexdigest() != "b52c3f8015adf5edc1424061c9592f42e3d2b6b03f2f4befee6be1f833d28ab9":
        raise ValueError("incorrect v5 anchor bytes")
    v5_path = Path("/tmp/ironheart-v5.ihbn")
    v5_path.write_bytes(v5_anchor)

    props = torch.cuda.get_device_properties(0)
    print(
        f"[modal_h100] GPU={torch.cuda.get_device_name(0)} "
        f"VRAM={props.total_memory / 1e9:.1f}GB CC={props.major}.{props.minor} "
        f"bf16_ok={torch.cuda.is_bf16_supported()} torch={torch.__version__}",
        flush=True,
    )

    out_dir = f"/vol/runs/{run_name}"
    os.makedirs(out_dir, exist_ok=True)

    safe_wall = min(max_wall_minutes, 75.0) if max_wall_minutes > 0 else 75.0

    cfg = gpu_train.TrainConfig(
        arch=arch,
        rules_id=3,
        v5_anchor_path=str(v5_path),
        v6_anchor_path="/app/anchors/v6.ihbn",
        gate_every=gate_every, gate_games=gate_games,
        qat_frac=.25,
        exact_belief_every=2 if iters <= 3 else 8,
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
        oracle_warmup_iters=oracle_warmup_iters,
        search_every=search_every,
        p_search=p_search,
        search_worlds=search_worlds,
        search_horizon=search_horizon,
        search_coef=search_coef,
        use_sinkhorn_belief=use_sinkhorn_belief,
        belief_eval_rows=belief_eval_rows,
        pass_every=pass_every,
        pass_deals=pass_deals,
        pass_candidates=pass_candidates,
        eval_every=eval_every,
        eval_games=eval_games,
        ckpt_every=ckpt_every,
        ckpt_minutes=ckpt_minutes,
        warm_start_dir="/app/models" if warm_start else "",
        widen_mode=widen_mode,
        out_dir=out_dir,
        compile_models=compile_models,
        bf16=bf16,
        resume=resume,
        profile_only=profile_only,
        max_wall_minutes=safe_wall,
        seed=seed,
    )
    return gpu_train.run_training(cfg, device_str="cuda", commit_fn=vol.commit)


@app.local_entrypoint()
def main(
    smoke: bool = False,
    run_name: str = "v7_playok_wta",
    arch: str = "v3",
    iters: int = 3000,
    batch_games: int = 8192,
    minibatch_size: int = 32768,
    ppo_epochs: int = 1,
    lr_play: float = 5e-5,
    lr_oracle: float = 1e-3,
    lr_belief: float = 1e-4,
    lr_pass: float = 1e-4,
    rnad_eta: float = 0.03,
    oracle_warmup_iters: int = 5,
    search_every: int = 4,
    p_search: float = 0.035,
    search_worlds: int = 2,
    search_horizon: int = 4,
    search_coef: float = 0.15,
    use_sinkhorn_belief: bool = True,
    belief_eval_rows: int = 256,
    pass_every: int = 5,
    pass_deals: int = 128,
    pass_candidates: int = 16,
    eval_every: int = 25,
    eval_games: int = 2048,
    ckpt_every: int = 25,
    ckpt_minutes: float = 8.0,
    warm_start: bool = True,
    widen_mode: str = "block_zero",
    resume: str = "auto",
    compile_models: bool = True,
    bf16: bool = True,
    profile_only: bool = False,
    max_wall_minutes: float = 75.0,
    gate_every: int = 50,
    gate_games: int = 512,
    seed: int = 42,
):
    if not warm_start:
        raise ValueError("v7 requires the frozen play, pass and belief anchors")
    if smoke:
        run_name += "_smoke"
        iters, batch_games, minibatch_size = 3, 256, 2048
        max_wall_minutes, oracle_warmup_iters = 5.0, 1
        search_every, pass_every, eval_every, ckpt_every, gate_every = 2, 2, 2, 1, 1
        pass_deals, pass_candidates, eval_games, belief_eval_rows, gate_games = 16, 4, 64, 16, 12
        compile_models = False
    v5 = subprocess.check_output(["git", "show", "713050afc4ad806d1177add36783202b5571a9b2:models/play.ihbn"], cwd=REPO_ROOT)
    res = train_h100.remote(
        v5_anchor=v5, gate_every=gate_every, gate_games=gate_games,
        run_name=run_name,
        arch=arch,
        iters=iters,
        batch_games=batch_games,
        minibatch_size=minibatch_size,
        ppo_epochs=ppo_epochs,
        lr_play=lr_play,
        lr_oracle=lr_oracle,
        lr_belief=lr_belief,
        lr_pass=lr_pass,
        rnad_eta=rnad_eta,
        oracle_warmup_iters=oracle_warmup_iters,
        search_every=search_every,
        p_search=p_search,
        search_worlds=search_worlds,
        search_horizon=search_horizon,
        search_coef=search_coef,
        use_sinkhorn_belief=use_sinkhorn_belief,
        belief_eval_rows=belief_eval_rows,
        pass_every=pass_every,
        pass_deals=pass_deals,
        pass_candidates=pass_candidates,
        eval_every=eval_every,
        eval_games=eval_games,
        ckpt_every=ckpt_every,
        ckpt_minutes=ckpt_minutes,
        warm_start=warm_start,
        widen_mode=widen_mode,
        resume=resume,
        compile_models=compile_models,
        bf16=bf16,
        profile_only=profile_only,
        max_wall_minutes=max_wall_minutes,
        seed=seed,
    )
    print("H100 run complete:", res)
