"""Launch from the repository root with `uvx --from modal modal run ml/modal_h100.py`.

Use `--v8` for the production v6 warm start and shared-first gate. Add `--smoke` for the five-minute preset. Both presets checkpoint to distinct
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

v7_play_best = REPO_ROOT / "models_v7/play_best.ihbn"
if v7_play_best.is_file():
    image = image.add_local_file(str(v7_play_best), remote_path="/app/models_v7/play_best.ihbn")


def _preflight_check(warm_start: bool) -> None:
    """Fail-fast verification of mounted `/app` assets before allocating GPU buffers."""
    for fname in ("utility_table.bin", "utility_table_pairwise.bin", "utility_table_shared_first.bin"):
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
    v6_anchor: bytes = b"",
    v8: bool = False,
    qat_frac: float = .25,
    human_frac: float = 0.12,
    pass_worlds: int = 4,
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
    rollout_compile_mode: str = "reduce-overhead",
    cd_symmetry_aug: bool = True,
    bf16: bool = True,
    profile_only: bool = False,
    max_wall_minutes: float = 75.0,
    gate_every: int = 50,
    gate_games: int = 512,
    seed: int = 42,
    background_commits: bool = True,
    explore_temp: float = 1.05,
    entropy_coef: float = 0.015,
    value_coef: float = -1.0,
    value_event_coef: float = -1.0,
    league_self_frac: float = -1.0,
    league_hist_frac: float = -1.0,
    league_champ_frac: float = -1.0,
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

    shipped = Path("/app/models/play.ihbn")
    v6_path = shipped
    v7_path = None
    if v8:
        if not warm_start or not 0 <= human_frac <= .25:
            raise ValueError("v8/v9 needs a warm start and human_frac between 0 and .25")
        if Path(run_name).name != run_name or not (run_name.startswith("v8_") or run_name.startswith("v9_")):
            raise ValueError("use a separate v8_ or v9_ run directory")
        if hashlib.sha256(v6_anchor).hexdigest() != "654196632d0d3a44c1b50311ce961fbf5c2cf003cac277170c650d835f33e7b7":
            raise ValueError("incorrect v6 anchor bytes")
        v6_path = Path("/tmp/ironheart-v6.ihbn")
        v6_path.write_bytes(v6_anchor)
        v7_path = Path("/app/models_v7/play_best.ihbn")
        if not v7_path.is_file():
            v7_path = Path("/vol/runs/v7_playok_wta_clean/play_best.ihbn")
        if hashlib.sha256(v7_path.read_bytes()).hexdigest() != "83bd80aece3f25d668cad43ef43bad18c73e382e0b07fd36e5b01ecf74d4c1b5":
            raise ValueError("incorrect iteration-800 v7 gate opponent")
        print(f"[modal_h100] v7 policy gate opponent {v7_path}", flush=True)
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
        v6_anchor_path=str(v6_path),
        v7_anchor_path=str(v7_path) if v8 else "",
        league_self_frac=league_self_frac if league_self_frac >= 0 else (.55 if v8 else .65),
        league_hist_frac=league_hist_frac if league_hist_frac >= 0 else (.15 if v8 else .20),
        league_champ_frac=league_champ_frac if league_champ_frac >= 0 else (.10 if v8 else 0.),
        league_human_frac=human_frac if v8 else 0.,
        value_coef=value_coef if value_coef >= 0 else (.14 if v8 else .08),
        value_event_coef=value_event_coef if value_event_coef >= 0 else (.75 if v8 else 0.),
        explore_temp=explore_temp,
        entropy_coef=entropy_coef,
        belief_gate_rows=32 if (v8 and lr_belief > 0) else 0,
        pass_shrinkage=v8,
        pass_worlds=pass_worlds,
        gate_every=gate_every, gate_games=gate_games,
        qat_frac=qat_frac,
        exact_belief_every=0 if lr_belief <= 0 else (2 if iters <= 3 else (4 if v8 else 8)),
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
        belief_eval_rows=0 if lr_belief <= 0 else belief_eval_rows,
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
        rollout_compile_mode=rollout_compile_mode,
        cd_symmetry_aug=cd_symmetry_aug,
        bf16=bf16,
        resume=resume,
        profile_only=profile_only,
        max_wall_minutes=safe_wall,
        seed=seed,
    )
    return gpu_train.run_training(cfg, device_str="cuda", commit_fn=vol.commit, background_commits=background_commits)


@app.function(
    image=image,
    gpu="H100",
    timeout=5400,
    volumes={"/vol": vol},
    retries=modal.Retries(max_retries=2, initial_delay=5.0, backoff_coefficient=2.0),
)
def train_v9_h100(
    recipe: str,
    run_name: str,
    iters: int = 1000,
    max_wall_minutes: float = 40.0,
    seed: int = 42,
    eval_every: int = 25,
    ckpt_every: int = 25,
    compile_models: bool = True,
    bf16: bool = True,
    qat: bool = True,
    lr_pass: float = 3e-5,
    pass_deals: int = 8,
    pass_candidates: int = 32,
    pass_worlds: int = 48,
    pass_kl_v5_coef: float = 0.15,
    pass_val_deals: int = 128,
    lr_value: float = 3e-4,
    value_batch_games: int = 4096,
    value_u01_coef: float = 4.0,
    lr_belief: float = 2e-5,
    belief_batch_games: int = 2048,
    belief_kl_v7_coef: float = 0.15,
    background_commits: bool = True,
) -> dict:
    import sys
    import torch

    vol.reload()
    os.makedirs("/vol/.cache/inductor", exist_ok=True)
    os.makedirs("/vol/.cache/triton", exist_ok=True)
    _preflight_check(warm_start=True)

    sys.path.insert(0, "/app/ml")
    import v9_train

    if Path(run_name).name != run_name or not run_name.startswith("v9_"):
        raise ValueError("use a separate v9_ run directory")

    props = torch.cuda.get_device_properties(0)
    print(
        f"[modal_h100/v9] recipe={recipe} run={run_name} GPU={torch.cuda.get_device_name(0)} "
        f"VRAM={props.total_memory / 1e9:.1f}GB torch={torch.__version__}",
        flush=True,
    )
    out_dir = f"/vol/runs/{run_name}"
    os.makedirs(out_dir, exist_ok=True)
    safe_wall = min(max_wall_minutes, 75.0) if max_wall_minutes > 0 else 45.0

    cfg = v9_train.V9Config(
        recipe=recipe,
        iters=iters,
        max_wall_minutes=safe_wall,
        seed=seed,
        warm_start_dir="/app/models",
        out_dir=out_dir,
        bf16=bf16,
        compile_models=compile_models,
        qat=qat,
        eval_every=eval_every,
        ckpt_every=ckpt_every,
        lr_pass=lr_pass,
        pass_deals=pass_deals,
        pass_candidates=pass_candidates,
        pass_worlds=pass_worlds,
        pass_kl_v5_coef=pass_kl_v5_coef,
        pass_val_deals=pass_val_deals,
        lr_value=lr_value,
        value_batch_games=value_batch_games,
        value_u01_coef=value_u01_coef,
        lr_belief=lr_belief,
        belief_batch_games=belief_batch_games,
        belief_kl_v7_coef=belief_kl_v7_coef,
    )
    return v9_train.run_v9(cfg, device_str="cuda", commit_fn=vol.commit, background_commits=background_commits)


@app.function(
    image=image,
    gpu="H100",
    timeout=3600,
    volumes={"/vol": vol},
    retries=modal.Retries(max_retries=2, initial_delay=5.0, backoff_coefficient=2.0),
)
def train_exit_h100(
    kind: str,
    run_name: str,
    data_dirs: list[str],
    init_checkpoint: str = "",
    epochs: int = 12,
    batch_size: int = 2048,
    lr: float = 3e-5,
    kl_anchor_coef: float = 0.20,
    play_temp: float = 0.015,
    play_rank_coef: float = 0.50,
    play_val_preserve_coef: float = 2.0,
    play_freeze_trunk: bool = False,
    pass_temp: float = 0.025,
    pass_list_coef: float = 0.25,
    pass_anchor_temp: float = 0.50,
    seed: int = 42,
) -> dict:
    import sys
    import torch

    vol.reload()
    _preflight_check(warm_start=True)
    sys.path.insert(0, "/app/ml")
    import train_gm_wta_exit as exit_mod

    if Path(run_name).name != run_name or not (run_name.startswith("v9_") or run_name.startswith("v10_")):
        raise ValueError("use a separate v9_ or v10_ run directory")

    out_dir = f"/vol/runs/{run_name}"
    os.makedirs(out_dir, exist_ok=True)
    print(
        f"[modal_h100/exit] kind={kind} run={run_name} GPU={torch.cuda.get_device_name(0)} "
        f"data_dirs={data_dirs}",
        flush=True,
    )
    cfg = exit_mod.ExitConfig(
        kind=kind,
        data_dirs=tuple(data_dirs),
        warm_start_dir="/app/models",
        init_checkpoint=init_checkpoint,
        out_dir=out_dir,
        rules_id=3,
        seed=seed,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        kl_anchor_coef=kl_anchor_coef,
        play_temp=play_temp,
        play_rank_coef=play_rank_coef,
        play_val_preserve_coef=play_val_preserve_coef,
        play_freeze_trunk=play_freeze_trunk,
        pass_temp=pass_temp,
        pass_list_coef=pass_list_coef,
        pass_anchor_temp=pass_anchor_temp,
    )
    return exit_mod.run_exit(cfg, device_str="cuda", commit_fn=vol.commit)


@app.local_entrypoint()
def main(
    recipe: str = "",
    data_dir: str = "",
    init_checkpoint: str = "",
    epochs: int = 12,
    batch_size: int = 2048,
    lr: float = 3e-5,
    kl_anchor_coef: float = 0.20,
    play_rank_coef: float = 0.50,
    play_val_preserve_coef: float = 2.0,
    play_freeze_trunk: bool = False,
    smoke: bool = False,
    v8: bool = False,
    qat_frac: float = -1.,
    human_frac: float = .12,
    pass_worlds: int = -1,
    run_name: str = "",
    arch: str = "v3",
    iters: int = 3000,
    batch_games: int = 8192,
    minibatch_size: int = 32768,
    ppo_epochs: int = 1,
    lr_play: float = 5e-5,
    lr_oracle: float = 1e-3,
    lr_belief: float = 1e-4,
    lr_pass: float = 1e-4,
    lr_value: float = 3e-4,
    rnad_eta: float = 0.03,
    oracle_warmup_iters: int = 5,
    search_every: int = -1,
    p_search: float = 0.035,
    search_worlds: int = -1,
    search_horizon: int = 4,
    search_coef: float = 0.15,
    use_sinkhorn_belief: bool = True,
    belief_eval_rows: int = 256,
    pass_every: int = -1,
    pass_deals: int = -1,
    pass_candidates: int = 16,
    pass_kl_v5_coef: float = 0.15,
    belief_kl_v7_coef: float = 0.15,
    value_u01_coef: float = 4.0,
    eval_every: int = 25,
    eval_games: int = 2048,
    ckpt_every: int = 25,
    ckpt_minutes: float = 8.0,
    warm_start: bool = True,
    widen_mode: str = "block_zero",
    resume: str = "auto",
    compile_models: bool = True,
    rollout_compile_mode: str = "reduce-overhead",
    cd_symmetry_aug: bool = True,
    bf16: bool = True,
    profile_only: bool = False,
    max_wall_minutes: float = 75.0,
    gate_every: int = 50,
    gate_games: int = 512,
    seed: int = 42,
    background_commits: bool = True,
):
    if recipe.startswith("exit-"):
        kind = recipe[len("exit-") :]
        dirs = [d.strip() for d in data_dir.split(",") if d.strip()]
        if not dirs:
            raise ValueError("exit-* recipes require --data-dir (comma-separated /vol/... dirs)")
        exit_run = run_name or f"v9_exit_{kind}_s{seed}"
        res = train_exit_h100.remote(
            kind=kind,
            run_name=exit_run,
            data_dirs=dirs,
            init_checkpoint=init_checkpoint,
            epochs=epochs,
            batch_size=batch_size,
            lr=lr,
            kl_anchor_coef=kl_anchor_coef,
            play_rank_coef=play_rank_coef,
            play_val_preserve_coef=play_val_preserve_coef,
            play_freeze_trunk=play_freeze_trunk,
            seed=seed,
        )
        print(f"H100 {recipe} run complete:", res)
        return

    if recipe == "v9-play-policy":
        v9_run = run_name or f"v9_play_anchored_s{seed}"
        v5 = (REPO_ROOT / "models_v5_play.ihbn").read_bytes() if (REPO_ROOT / "models_v5_play.ihbn").is_file() else subprocess.check_output(
            ["git", "show", "713050afc4ad806d1177add36783202b5571a9b2:models/play.ihbn"], cwd=REPO_ROOT
        )
        v6 = (REPO_ROOT / "models/play.ihbn").read_bytes()
        res = train_h100.remote(
            v8=True,
            qat_frac=1.0,
            v6_anchor=v6,
            v5_anchor=v5,
            human_frac=0.20,
            league_self_frac=0.45,
            league_hist_frac=0.10,
            league_champ_frac=0.15,
            explore_temp=1.00,
            entropy_coef=0.005,
            value_coef=0.20,
            value_event_coef=0.35,
            rnad_eta=0.06,
            lr_play=3e-5 if lr_play == 5e-5 else lr_play,
            lr_oracle=lr_oracle,
            lr_belief=0.0,
            lr_pass=0.0,
            pass_every=0,
            pass_worlds=8,
            gate_every=gate_every,
            gate_games=gate_games,
            run_name=v9_run,
            arch=arch,
            iters=iters,
            batch_games=batch_games,
            minibatch_size=minibatch_size,
            ppo_epochs=ppo_epochs,
            oracle_warmup_iters=oracle_warmup_iters,
            search_every=8 if search_every == -1 else search_every,
            p_search=0.05,
            search_worlds=4 if search_worlds == -1 else search_worlds,
            search_horizon=search_horizon,
            search_coef=0.20,
            use_sinkhorn_belief=False,
            belief_eval_rows=0,
            eval_every=eval_every,
            eval_games=eval_games,
            ckpt_every=ckpt_every,
            ckpt_minutes=ckpt_minutes,
            warm_start=True,
            widen_mode=widen_mode,
            resume=resume,
            compile_models=compile_models,
            rollout_compile_mode=rollout_compile_mode,
            cd_symmetry_aug=cd_symmetry_aug,
            bf16=bf16,
            profile_only=profile_only,
            max_wall_minutes=max_wall_minutes,
            seed=seed,
            background_commits=background_commits,
        )
        print("H100 v9-play-policy run complete:", res)
        return

    if recipe:
        v9_run = run_name or f"{recipe.replace('-', '_')}_s{seed}"
        if smoke:
            v9_run += "_smoke"
            iters = min(iters, 3)
            max_wall_minutes = 5.0
            eval_every = 2
            ckpt_every = 2
            compile_models = False
        res = train_v9_h100.remote(
            recipe=recipe,
            run_name=v9_run,
            iters=iters,
            max_wall_minutes=max_wall_minutes,
            seed=seed,
            eval_every=eval_every,
            ckpt_every=ckpt_every,
            compile_models=compile_models,
            bf16=bf16,
            lr_pass=lr_pass if lr_pass != 1e-4 else 3e-5,
            pass_deals=pass_deals if pass_deals > 0 else 8,
            pass_candidates=pass_candidates if pass_candidates != 16 else 32,
            pass_worlds=pass_worlds if pass_worlds > 0 else 48,
            pass_kl_v5_coef=pass_kl_v5_coef,
            pass_val_deals=32 if smoke else 128,
            lr_value=lr_value,
            value_batch_games=256 if smoke else 4096,
            value_u01_coef=value_u01_coef,
            lr_belief=lr_belief if lr_belief != 1e-4 else 2e-5,
            belief_batch_games=256 if smoke else 2048,
            belief_kl_v7_coef=belief_kl_v7_coef,
            background_commits=background_commits,
        )
        print("H100 v9 run complete:", res)
        return

    run_name = run_name or ("v8_shared_first_v6" if v8 else "v7_playok_wta")
    if qat_frac == -1:
        qat_frac = 1. if v8 else .25
    if search_every == -1:
        search_every = 8 if v8 else 4
    if search_worlds == -1:
        search_worlds = 4 if v8 else 2
    if pass_deals == -1:
        pass_deals = 64 if v8 else 128
    if pass_every == -1:
        pass_every = 2 if v8 else 5
    if pass_worlds == -1:
        pass_worlds = 8 if v8 else 4
    if not warm_start:
        raise ValueError("v7 requires the frozen play, pass and belief anchors")
    if smoke:
        run_name += "_smoke"
        iters, batch_games, minibatch_size = 3, 256, 2048
        max_wall_minutes, oracle_warmup_iters = 5.0, 1
        search_every, pass_every, eval_every, ckpt_every, gate_every = 2, 2, 2, 1, 1
        pass_deals, pass_candidates, eval_games, belief_eval_rows, gate_games = 16, 4, 64, 16, 12
        compile_models = False
    v5 = (REPO_ROOT / "models_v5_play.ihbn").read_bytes() if (REPO_ROOT / "models_v5_play.ihbn").is_file() else subprocess.check_output(
        ["git", "show", "713050afc4ad806d1177add36783202b5571a9b2:models/play.ihbn"], cwd=REPO_ROOT
    )
    if v8:
        v6 = (REPO_ROOT / "models_v6_play.ihbn").read_bytes() if (REPO_ROOT / "models_v6_play.ihbn").is_file() else subprocess.check_output(
            ["git", "show", "c27e89dbe51bb315e306e11e0e60e7ed7d67df4d:models/play.ihbn"], cwd=REPO_ROOT
        )
    else:
        v6 = b""
    res = train_h100.remote(
        v8=v8, qat_frac=qat_frac, v6_anchor=v6, human_frac=human_frac, pass_worlds=pass_worlds,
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
        rollout_compile_mode=rollout_compile_mode,
        cd_symmetry_aug=cd_symmetry_aug,
        bf16=bf16,
        profile_only=profile_only,
        max_wall_minutes=max_wall_minutes,
        seed=seed,
        background_commits=background_commits,
    )
    print("H100 run complete:", res)
