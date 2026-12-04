"""Run IronHeart v11 ExIt (`exit-play`, `exit-belief`, `exit-pass`) on Modal H100.

Uses the audited & fixed `ml/train_gm_wta_exit.py` + `ml/gpu_belief_dp.py` against
fresh v10-search-enabled IHDS shards stored on Modal volume `ironheart-v7-gpu`.

Launch from repo root (on macbook):
    uv run --with modal modal run ml/modal_v11_exit.py --kind play --data-rel data/gm_wta_v11/play
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_LOCAL = REPO_ROOT / "models"

app = modal.App("ironheart-v11-exit")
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
    timeout=2400,
    volumes={"/vol": vol},
)
def run_v11_exit_h100(
    kind: str,
    data_rels: list[str],
    run_name: str,
    init_checkpoint_rel: str = "",
    epochs: int = 12,
    batch_size: int = 2048,
    lr: float = 3e-5,
    kl_anchor_coef: float = 0.20,
    belief_exact_steps: int = 8,
    play_val_preserve_coef: float = 2.0,
    human_meta_rel: str = "",
    human_real_frac: float = 0.0,
    seed: int = 42,
) -> dict:
    sys.path.insert(0, "/app/ml")
    import torch
    from train_gm_wta_exit import ExitConfig, run_exit

    vol.reload()
    data_dirs = tuple(str(Path("/vol") / r) for r in data_rels)
    out_dir = Path("/vol/runs") / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    init_ckpt = str(Path("/vol") / init_checkpoint_rel) if init_checkpoint_rel else ""
    hm_path = str(Path("/vol") / human_meta_rel) if human_meta_rel else ""

    print(
        f"[modal_v11_exit] GPU={torch.cuda.get_device_name(0)} kind={kind} "
        f"data_dirs={data_dirs} init_ckpt={init_ckpt or 'models/shipped'} "
        f"human_meta={hm_path or 'none'} real_frac={human_real_frac}",
        flush=True,
    )

    cfg = ExitConfig(
        kind=kind,
        data_dirs=data_dirs,
        warm_start_dir="/app/models",
        init_checkpoint=init_ckpt,
        out_dir=str(out_dir),
        rules_id=3,
        seed=seed,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        kl_anchor_coef=kl_anchor_coef,
        qat=True,
        belief_exact_steps=belief_exact_steps,
        play_val_preserve_coef=play_val_preserve_coef,
        human_meta_bundle=hm_path,
        human_real_frac=human_real_frac,
    )
    summary = run_exit(cfg, device_str="cuda", commit_fn=vol.commit)
    vol.commit()

    fname_map = {
        "play": ("play_best.ihbn", "play_latest.ihbn"),
        "belief": ("belief_best.ihbn", "belief_latest.ihbn"),
        "pass": ("pass_best.ihbn", "pass_latest.ihbn"),
    }
    best_name, latest_name = fname_map[kind]
    best_p = out_dir / best_name
    latest_p = out_dir / latest_name
    return {
        "summary": summary,
        "best_bytes": best_p.read_bytes() if best_p.is_file() else b"",
        "latest_bytes": latest_p.read_bytes() if latest_p.is_file() else b"",
        "best_name": best_name,
        "latest_name": latest_name,
    }


@app.local_entrypoint()
def main(
    kind: str = "play",
    data_rel: str = "data/gm_wta_v11/play",
    run_name: str = "v11_exit_play",
    init_ckpt_rel: str = "",
    epochs: int = 12,
    batch_size: int = 2048,
    lr: float = 3e-5,
    kl_anchor: float = 0.20,
    belief_exact_steps: int = 8,
    human_meta_rel: str = "",
    human_real_frac: float = 0.0,
    out_dir: str = "/tmp/v11_exit_out",
):
    data_rels = [s.strip() for s in data_rel.split(",") if s.strip()]
    res = run_v11_exit_h100.remote(
        kind=kind,
        data_rels=data_rels,
        run_name=run_name,
        init_checkpoint_rel=init_ckpt_rel,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        kl_anchor_coef=kl_anchor,
        belief_exact_steps=belief_exact_steps,
        human_meta_rel=human_meta_rel,
        human_real_frac=human_real_frac,
    )
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if res["best_bytes"]:
        (out / res["best_name"]).write_bytes(res["best_bytes"])
    if res["latest_bytes"]:
        (out / res["latest_name"]).write_bytes(res["latest_bytes"])
    (out / f"{kind}_summary.json").write_text(json.dumps(res["summary"], indent=2), encoding="utf-8")
    print(f"[modal_v11_exit] saved to {out}")
    print(json.dumps(res["summary"], indent=2))
