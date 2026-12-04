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


@app.function(
    image=_base_image,
    gpu="H100",
    timeout=900,
    volumes={"/vol": vol},
)
def run_human_play_h100(
    bundle_rel: str = "data/human_play_v4_bundle.pt",
    run_name: str = "v12_human_play",
    steps: int = 600,
    batch_size: int = 512,
    lr: float = 1e-4,
    weight_decay: float = 2e-3,
    kl_anchor: float = 0.08,
    label_smoothing: float = 0.02,
    freeze_trunk: bool = False,
    qat: bool = True,
    eval_every: int = 20,
    seed: int = 42,
    ema_decay: float = 0.985,
    calibrate_temp: bool = True,
    elo_w1600: float = 1.0,
    elo_w1800: float = 1.0,
    sweep: bool = False,
    sweep_v3: bool = False,
    canonical_rel: str = "",
) -> dict:
    """Retrain HumanPlayNet on Modal H100 from a zero-leakage PlayOK human bundle."""
    sys.path.insert(0, "/app/ml")
    import shutil
    import torch
    import human_meta

    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    bundle_path = Path("/vol") / bundle_rel
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Missing bundle on volume: {bundle_path}")

    raw_meta = torch.load(bundle_path, map_location="cpu", weights_only=False)
    bundle_meta = raw_meta.get("meta", {})
    pass_fit_info = raw_meta.get("pass_fit_info", {})
    del raw_meta

    out_root = Path("/vol/runs") / run_name
    hp_dir = out_root / "human_meta_play"
    hp_dir.mkdir(parents=True, exist_ok=True)

    print(
        f"[modal_human_play] GPU={torch.cuda.get_device_name(0)} bundle={bundle_path} "
        f"train_nf={bundle_meta.get('n_play_nf_train')} val_nf={bundle_meta.get('n_play_nf_val')} "
        f"sweep={sweep} sweep_v3={sweep_v3} ema={ema_decay} cal_T={calibrate_temp} "
        f"elo_w=({elo_w1600},{elo_w1800})",
        flush=True,
    )

    trial_bytes: dict[str, bytes] = {}
    if sweep or sweep_v3:
        # Small principled sweep with EMA + zero-leakage internal train-only temperature calibration
        if sweep_v3:
            candidates = [
                {"tag": "v3_unif_kl03_wd5e3", "steps": 800, "lr": 1.0e-4, "wd": 5.0e-3, "kl": 0.03, "ls": 0.02, "ema": 0.990, "w1600": 1.0, "w1800": 1.0},
                {"tag": "v3_elo15_20_kl03_wd5e3", "steps": 800, "lr": 1.0e-4, "wd": 5.0e-3, "kl": 0.03, "ls": 0.02, "ema": 0.990, "w1600": 1.5, "w1800": 2.0},
                {"tag": "v3_elo15_20_kl025_wd8e3", "steps": 900, "lr": 8.0e-5, "wd": 8.0e-3, "kl": 0.025, "ls": 0.02, "ema": 0.992, "w1600": 1.5, "w1800": 2.0},
                {"tag": "v3_elo125_15_kl025_wd7e3", "steps": 850, "lr": 9.0e-5, "wd": 7.0e-3, "kl": 0.025, "ls": 0.015, "ema": 0.990, "w1600": 1.25, "w1800": 1.5},
            ]
        else:
            candidates = [
                {"tag": "kl06_s700_ema985", "steps": 700, "lr": 1.0e-4, "wd": 3.0e-3, "kl": 0.06, "ls": 0.02, "ema": 0.985, "w1600": elo_w1600, "w1800": elo_w1800},
                {"tag": "kl04_s700_ema985", "steps": 700, "lr": 1.0e-4, "wd": 3.0e-3, "kl": 0.04, "ls": 0.02, "ema": 0.985, "w1600": elo_w1600, "w1800": elo_w1800},
                {"tag": "kl03_s800_ema990", "steps": 800, "lr": 1.0e-4, "wd": 5.0e-3, "kl": 0.03, "ls": 0.02, "ema": 0.990, "w1600": elo_w1600, "w1800": elo_w1800},
            ]
        trials = []
        best_trial = None
        best_dir = None
        for cand in candidates:
            c_dir = hp_dir / "trials" / cand["tag"]
            c_dir.mkdir(parents=True, exist_ok=True)
            print(f"[modal_human_play] === Trial {cand['tag']} ===", flush=True)
            s = human_meta.train_human_meta_play(
                bundle_path=bundle_path,
                init_play_path="/app/models/play.ihbn",
                out_dir=c_dir,
                device_str="cuda",
                steps=cand["steps"],
                batch_size=batch_size,
                lr=cand["lr"],
                weight_decay=cand["wd"],
                kl_anchor=cand["kl"],
                label_smoothing=cand["ls"],
                freeze_trunk=freeze_trunk,
                qat=qat,
                eval_every=eval_every,
                seed=seed,
                ema_decay=cand["ema"],
                calibrate_temp=calibrate_temp,
                elo_w1600=float(cand.get("w1600", 1.0)),
                elo_w1800=float(cand.get("w1800", 1.0)),
            )
            entry = {"config": cand, "summary": s}
            trials.append(entry)
            trial_bytes[cand["tag"]] = (c_dir / "human_meta_play.ihbn").read_bytes()
            q_nll = float(s["best_quantized"]["val_nll"])
            if best_trial is None or q_nll < float(best_trial["summary"]["best_quantized"]["val_nll"]):
                best_trial = entry
                best_dir = c_dir
        assert best_trial is not None and best_dir is not None
        shutil.copy2(best_dir / "human_meta_play.ihbn", hp_dir / "human_meta_play.ihbn")
        shutil.copy2(best_dir / "human_meta_play_latest.ihbn", hp_dir / "human_meta_play_latest.ihbn")
        hp_summary = dict(best_trial["summary"])
        hp_summary["exported_ihbn"] = str(hp_dir / "human_meta_play.ihbn")
        hp_summary["selected_config"] = best_trial["config"]
        hp_summary["trials"] = trials
    else:
        hp_summary = human_meta.train_human_meta_play(
            bundle_path=bundle_path,
            init_play_path="/app/models/play.ihbn",
            out_dir=hp_dir,
            device_str="cuda",
            steps=steps,
            batch_size=batch_size,
            lr=lr,
            weight_decay=weight_decay,
            kl_anchor=kl_anchor,
            label_smoothing=label_smoothing,
            freeze_trunk=freeze_trunk,
            qat=qat,
            eval_every=eval_every,
            seed=seed,
            ema_decay=ema_decay,
            calibrate_temp=calibrate_temp,
            elo_w1600=elo_w1600,
            elo_w1800=elo_w1800,
        )
        hp_summary["selected_config"] = {
            "steps": steps,
            "batch_size": batch_size,
            "lr": lr,
            "wd": weight_decay,
            "kl": kl_anchor,
            "ls": label_smoothing,
            "ema": ema_decay,
            "calibrate_temp": calibrate_temp,
            "elo_w1600": elo_w1600,
            "elo_w1800": elo_w1800,
            "freeze_trunk": freeze_trunk,
            "qat": qat,
            "seed": seed,
        }

    hp_summary["bundle_rel"] = bundle_rel
    hp_summary["bundle_meta"] = bundle_meta
    hp_summary["pass_fit_info"] = pass_fit_info

    canonical_vol_path = ""
    if canonical_rel:
        dst = Path("/vol") / canonical_rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(hp_dir / "human_meta_play.ihbn", dst)
        canonical_vol_path = str(dst)
        hp_summary["canonical_ihbn"] = canonical_vol_path

    (hp_dir / "train_summary.json").write_text(json.dumps(hp_summary, indent=2), encoding="utf-8")
    vol.commit()

    print(
        f"[modal_human_play] DONE best_step={hp_summary['best_step']} "
        f"val_nll={hp_summary['best_quantized']['val_nll']:.4f} "
        f"val_top1={hp_summary['best_quantized']['val_top1']*100:.2f}% "
        f"val_top2={hp_summary['best_quantized']['val_top2']*100:.2f}% "
        f"vol={hp_dir / 'human_meta_play.ihbn'}"
        + (f" canonical={canonical_vol_path}" if canonical_vol_path else ""),
        flush=True,
    )
    return {
        "human_play_summary": hp_summary,
        "human_meta_play_bytes": (hp_dir / "human_meta_play.ihbn").read_bytes(),
        "trial_bytes": trial_bytes,
        "vol_ihbn_path": str(hp_dir / "human_meta_play.ihbn"),
        "canonical_vol_path": canonical_vol_path,
    }


@app.local_entrypoint()
def main(
    bundle_rel: str = "data/playok_human_meta.pt",
    run_name: str = "v11_human_meta",
    play_only: bool = False,
    human_play_steps: int = 400,
    hp_lr: float = 1e-4,
    hp_wd: float = 2e-3,
    hp_kl: float = 0.08,
    hp_ls: float = 0.02,
    hp_elo_w1600: float = 1.0,
    hp_elo_w1800: float = 1.0,
    hp_sweep: bool = False,
    hp_sweep_v3: bool = False,
    canonical_rel: str = "",
    iters: int = 200,
    rollout_games: int = 512,
    real_frac: float = 0.15,
    qs_oversample: float = 2.0,
    lr: float = 2e-5,
    kl_anchor: float = 0.15,
    out_dir: str = "/tmp/v11_human_meta_out",
):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if play_only:
        res = run_human_play_h100.remote(
            bundle_rel=bundle_rel,
            run_name=run_name,
            steps=human_play_steps,
            lr=hp_lr,
            weight_decay=hp_wd,
            kl_anchor=hp_kl,
            label_smoothing=hp_ls,
            elo_w1600=hp_elo_w1600,
            elo_w1800=hp_elo_w1800,
            sweep=hp_sweep,
            sweep_v3=hp_sweep_v3,
            canonical_rel=canonical_rel,
        )
        (out / "human_meta_play.ihbn").write_bytes(res["human_meta_play_bytes"])
        if res.get("trial_bytes"):
            t_dir = out / "trials"
            t_dir.mkdir(parents=True, exist_ok=True)
            for tag, b in res["trial_bytes"].items():
                (t_dir / f"{tag}.ihbn").write_bytes(b)
        summary = {
            "human_play_summary": res["human_play_summary"],
            "vol_ihbn_path": res["vol_ihbn_path"],
            "canonical_vol_path": res["canonical_vol_path"],
        }
        (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[modal_human_meta] saved HumanPlayNet artifact to {out / 'human_meta_play.ihbn'}")
        print(json.dumps(summary, indent=2))
        return

    res = run_human_meta_h100.remote(
        bundle_rel=bundle_rel,
        run_name=run_name,
        human_play_steps=human_play_steps,
        outer_iters=iters,
        rollout_games=rollout_games,
        real_frac=real_frac,
        qs_oversample=qs_oversample,
        lr=lr,
        kl_anchor=kl_anchor,
    )
    (out / "human_meta_play.ihbn").write_bytes(res["human_meta_play_bytes"])
    (out / "belief_outer.ihbn").write_bytes(res["belief_outer_bytes"])
    summary = {
        "human_play_summary": res["human_play_summary"],
        "outer_belief_summary": res["outer_belief_summary"],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[modal_human_meta] saved artifacts to {out}")
    print(json.dumps(summary, indent=2))
