"""Run PlayOK Human-Meta + Outer-Learning BeliefNet (`v11_belief_outer`) on Modal H100.

Launch from repo root (on macbook):
    uv run --with modal modal run ml/modal_human_meta.py --iters 200 --real-frac 0.15
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_LOCAL = REPO_ROOT / "models"

app = modal.App("ironheart-v11-human-meta")
vol = modal.Volume.from_name("ironheart-v7-gpu", create_if_missing=True)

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
    .add_local_dir(
        str(MODELS_LOCAL),
        remote_path="/app/models",
        ignore=["*.pt", "*.tmp", ".DS_Store"],
    )
)


@app.function(
    image=_base_image,
    gpu="H100",
    timeout=1800,
    volumes={"/vol": vol},
)
def run_human_meta_h100(
    bundle_rel: str = "data/playok_human_meta.pt",
    run_name: str = "v11_human_meta",
    human_play_steps: int = 400,
    outer_iters: int = 200,
    rollout_games: int = 512,
    minibatch_size: int = 2048,
    real_frac: float = 0.15,
    qs_oversample: float = 2.0,
    lr: float = 2e-5,
    kl_anchor: float = 0.15,
    seed: int = 42,
) -> dict:
    sys.path.insert(0, "/app/ml")
    import torch
    import human_meta

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    bundle_path = Path("/vol") / bundle_rel
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Missing bundle on volume: {bundle_path}")

    out_root = Path("/vol/runs") / run_name
    hp_dir = out_root / "human_meta_play"
    ob_dir = out_root / "belief_outer"
    hp_dir.mkdir(parents=True, exist_ok=True)
    ob_dir.mkdir(parents=True, exist_ok=True)

    print(f"[modal_human_meta] GPU={torch.cuda.get_device_name(0)} bundle={bundle_path}", flush=True)

    hp_summary = human_meta.train_human_meta_play(
        bundle_path=bundle_path,
        init_play_path="/app/models/play.ihbn",
        out_dir=hp_dir,
        device_str="cuda",
        steps=human_play_steps,
        batch_size=512,
        lr=1e-4,
        kl_anchor=0.15,
        label_smoothing=0.03,
        freeze_trunk=False,
        qat=True,
        eval_every=25,
        seed=seed,
    )
    print(f"[modal_human_meta] human_meta_play done: {json.dumps(hp_summary)}", flush=True)

    ob_summary = human_meta.train_outer_belief(
        bundle_path=bundle_path,
        init_belief_path="/app/models/belief.ihbn",
        play_model_path="/app/models/play.ihbn",
        pass_model_path="/app/models/pass.ihbn",
        human_play_path=hp_dir / "human_meta_play.ihbn",
        out_dir=ob_dir,
        device_str="cuda",
        iters=outer_iters,
        rollout_games=rollout_games,
        minibatch_size=minibatch_size,
        real_frac=real_frac,
        real_scope="all",
        qs_oversample=qs_oversample,
        lr=lr,
        kl_anchor=kl_anchor,
        qs_weight=2.0,
        brier_weight=0.25,
        qat=True,
        eval_every=10,
        seed=seed,
    )
    print(f"[modal_human_meta] belief_outer done: {json.dumps(ob_summary)}", flush=True)

    vol.commit()

    return {
        "human_play_summary": hp_summary,
        "outer_belief_summary": ob_summary,
        "human_meta_play_bytes": (hp_dir / "human_meta_play.ihbn").read_bytes(),
        "belief_outer_bytes": (ob_dir / "belief_outer.ihbn").read_bytes(),
    }


@app.local_entrypoint()
def main(
    run_name: str = "v11_human_meta",
    human_play_steps: int = 400,
    iters: int = 200,
    rollout_games: int = 512,
    real_frac: float = 0.15,
    qs_oversample: float = 2.0,
    lr: float = 2e-5,
    kl_anchor: float = 0.15,
    out_dir: str = "/tmp/v11_human_meta_out",
):
    res = run_human_meta_h100.remote(
        run_name=run_name,
        human_play_steps=human_play_steps,
        outer_iters=iters,
        rollout_games=rollout_games,
        real_frac=real_frac,
        qs_oversample=qs_oversample,
        lr=lr,
        kl_anchor=kl_anchor,
    )
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "human_meta_play.ihbn").write_bytes(res["human_meta_play_bytes"])
    (out / "belief_outer.ihbn").write_bytes(res["belief_outer_bytes"])
    summary = {
        "human_play_summary": res["human_play_summary"],
        "outer_belief_summary": res["outer_belief_summary"],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[modal_human_meta] saved artifacts to {out}")
    print(json.dumps(summary, indent=2))
