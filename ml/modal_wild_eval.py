"""Run the 556-hand PlayOK In-The-Wild Human Benchmark on Modal H100 in ~5 seconds.

Evaluates any candidate `.ihbn` belief/play models alongside v8 & v10 baselines
against real PlayOK human hands stored on Modal volume `ironheart-v7-gpu`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_LOCAL = REPO_ROOT / "models"

app = modal.App("ironheart-wild-eval")
vol = modal.Volume.from_name("ironheart-v7-gpu", create_if_missing=True)

_base_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch==2.6.0", "numpy==2.2.3")
    .add_local_dir(
        str(REPO_ROOT / "ml"),
        remote_path="/app/ml",
        ignore=[
            ".venv", "__pycache__", "data", "checkpoints", "opt_reviews",
            "*.pyc", "*.pt", "*.ihbn", ".DS_Store", ".pytest_cache",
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


@app.function(image=_base_image, gpu="H100", timeout=600, volumes={"/vol": vol})
def eval_wild_h100(
    belief_specs: list[tuple[str, str]],
    play_specs: list[tuple[str, str]],
    jsonl_rel: str = "data/live_hands_all.jsonl",
    split: str = "all",
) -> dict:
    sys.path.insert(0, "/app/ml")
    import subprocess

    vol.reload()
    cmd = [
        sys.executable,
        "/app/ml/playok_wild_eval.py",
        "--input",
        str(Path("/vol") / jsonl_rel),
        "--split",
        split,
        "--device",
        "cuda",
        "--json-out",
        "/tmp/wild_out.json",
    ]
    for name, path in belief_specs:
        cmd.extend(["--belief", f"{name}={path}"])
    for name, path in play_specs:
        cmd.extend(["--play", f"{name}={path}"])
    res = subprocess.run(cmd, capture_output=True, text=True, check=True)
    print(res.stdout, flush=True)
    if res.stderr:
        print(res.stderr, flush=True)
    return json.loads(Path("/tmp/wild_out.json").read_text(encoding="utf-8"))


@app.local_entrypoint()
def main(
    belief: str = "",
    play: str = "",
    split: str = "all",
    out_json: str = "/tmp/wild_eval_v11.json",
):
    b_specs = []
    for item in [s.strip() for s in belief.split(",") if s.strip()]:
        k, v = item.split("=", 1)
        b_specs.append((k, v))
    p_specs = []
    for item in [s.strip() for s in play.split(",") if s.strip()]:
        k, v = item.split("=", 1)
        p_specs.append((k, v))
    if not b_specs:
        b_specs = [("v10", "/app/models/belief.ihbn")]
    if not p_specs:
        p_specs = [("v10", "/app/models/play.ihbn")]
    out = eval_wild_h100.remote(b_specs, p_specs, split=split)
    Path(out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"[modal_wild_eval] wrote {out_json}")
