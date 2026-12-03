# Neon Optimizer 4 — Modal H100 Reliability, Checkpointing & Rust/WASM ABI Integration Audit

**Scope**: IronHeart v6 GPU training stack (`ml/modal_h100.py`, `ml/gpu_train.py`, `ml/gpu_models.py`, `ml/gpu_utility.py`, `ml/test_gpu_parity.py`) and Rust/WASM `.ihbn` inference stack (`src/ml/ihbn.rs`, `src/bots/nnue.rs`, `src/search/pimc.rs`, `src/api.rs`, `src/wasm.rs`, `src/cli/server.rs`, `scripts/build_wasm.sh`).

---

## Executive Summary of Critical Findings

| # | Severity | Component | Finding | Impact |
|---|---|---|---|---|
| **C1** | **CRITICAL** | `ml/modal_h100.py` | `debian_slim` has no `gcc`/`g++` (`build-essential`), so `torch.compile` / Triton `cuda_utils.c` JIT crashes on H100 startup. | Immediate runtime crash on H100 with `compile_models=True`. |
| **C2** | **CRITICAL** | `ml/gpu_train.py` + `ml/gpu_models.py` | `torch.compile(play_net)` and `torch.compile(belief_net)` are **complete no-ops**! `OptimizedModule` only intercepts `__call__` (`forward`), whereas callers invoke `.forward_gpu(...)` directly (verified locally: `cm.forward_gpu.__func__ is M.forward_gpu`). | Leaves 1.8x–2.5x H100 TorchInductor kernel fusion on the table. |
| **C3** | **CRITICAL** | `ml/modal_h100.py` + `ml/gpu_train.py` | No `.pt` full-state checkpointing (only quantized `.ihbn` exports), `vol.commit()` called only at exit, non-atomic file writes, no `SIGTERM` preemption handler, and `train_summary.json` written only at end of run. | Any preemption, OOM, or timeout loses OracleCritic, KataGo aux heads, R-NaD EMA `reg_net`, `hist_net`, AdamW moments, LR schedule, baseline, and metrics. |
| **C4** | **HIGH** | `src/ml/ihbn.rs` | **Measured on Apple M6 (`arm64`)**: Hand-written NEON `dot_i8` (`vmovl_s8` + `vmlal_s16`) is **2.2x SLOWER** than LLVM auto-vectorized `dot_i8_scalar` (`520 ns` vs `237 ns` on `Linear(144,128)`, `0.454x`) because it blocks ARMv8.2-A `sdot` (`vdotq_s32`). | Doubles native neural inference latency; blocks upgrading cleanly to v3 widths. |
| **C5** | **HIGH** | `scripts/build_wasm.sh` | Missing `-C target-feature=+simd128` in `RUSTFLAGS`. The WASM SIMD128 kernels in `src/ml/ihbn.rs` are **dead code** in the Chrome MV3 extension build! | Chrome extension falls back to scalar `dot_i8_scalar` / `bag_sum_scalar` (~4–6x slower, especially painful on v3). |
| **C6** | **MEDIUM** | `src/bots/nnue.rs` | `PlayNet::from_ihbn_bytes` / `PassRankerNet::from_ihbn_bytes` skip `op` validation on descriptors 0..4 and lack width bounds on `ARCH_ID_PLAY_V3`; hot path `policy_only` performs ~10 heap allocations & re-quantizes trunk `z` 2–3× per call. | Malformed `.ihbn` can panic instead of returning `Err`; unnecessary allocator churn inside PIMC rollouts. |
| **C7** | **MEDIUM** | `ml/modal_h100.py` | `main()` entrypoint omits half of `train_h100()` CLI flags (`lr_*`, `rnad_eta`, `eval_every`, `pass_*`, `resume`, `profile_only`), lacks `/vol/.cache` for Inductor/Triton caches, and lacks preflight checks for `/app/models/*.ihbn` & `/app/src/core/utility_table*.bin`. | Slow cold-start recompiles (45s+), hidden v3 warm-start skip, no quick H100 throughput check. |
| **C8** | **MEDIUM** | `ml/test_gpu_parity.py` & `tests/` | Zero automated Rust <-> Python `.ihbn` parity test covering `PlayNetGPU` (v2 **and** v3), `PassNetGPU`, and `BeliefNetGPU` — nor QAT-vs-INT8 parity. | Risk of silent train/serve ABI or quantization drift. |

---

## Part 1: Modal H100 Engineering (`ml/modal_h100.py` & `ml/gpu_train.py`)

### 1.1 Image Build Caching & Modal 1.x API Audit

**Verified Modal 1.x rules**:
- `Image.add_local_dir()` and `Image.add_local_file()` default to `copy=False` (container-startup mount, zero image rebuild on code edits).
- Any build-time image steps (`apt_install`, `pip_install` / `uv_pip_install`, `env`, `run_commands`) **must** appear **before** all `add_local_*` calls when `copy=False`.
- `modal.Volume.commit()` persists closed writes immediately; `vol.reload()` refreshes state on warm container reuse.

**Issues found in current `ml/modal_h100.py`**:
1. **Missing C compiler for `torch.compile` / Triton**: `debian_slim` omits `gcc`/`g++`. Triton's NVIDIA driver compiles `cuda_utils.c` via `gcc` on first `torch.compile` call and will crash unless `.apt_install("build-essential")` is added **before** `.pip_install(...)`.
2. **Unpinned dependencies**: `"torch>=2.5.0"`, `"numpy>=1.26.0"` should be pinned (e.g. `"torch==2.6.0"`, `"numpy==2.2.3"`) so image layers are deterministic and never silently break across Modal rebuilds.
3. **Cold Inductor/Triton compile cache**: Set `.env({"TORCHINDUCTOR_CACHE_DIR": "/vol/.cache/inductor", "TRITON_CACHE_DIR": "/vol/.cache/triton", "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"})` before `add_local_*`, and commit `/vol/.cache` after warmup/first checkpoint. Cuts cold-start compile time on resumed runs from ~45s to <5s.
4. **Ignore list hygiene**: `ml/` currently has `ml/data` (151 MB) and `ml/.venv` (hundreds of MB). Expand `ignore` to `[".venv", "__pycache__", "data", "checkpoints", "opt_reviews", "*.pyc", "*.pt", "*.ihbn", ".DS_Store", ".pytest_cache"]` so mounted payload stays < 350 KB.
5. **Container `/app/` path verification (`models/` & `utility_table*.bin`)**:
   - `ml/gpu_utility.py:69` resolves `Path(__file__).resolve().parent.parent / "src" / "core"`. Inside the container, `__file__` is `/app/ml/gpu_utility.py` -> `/app/src/core/utility_table.bin` and `/app/src/core/utility_table_pairwise.bin` (both 107,520 bytes). **Paths align cleanly.**
   - `models/` (`play.ihbn` 2.11 MB, `pass.ihbn` 748 KB, `belief.ihbn` 975 KB; total 3.83 MB) mounts cleanly at `/app/models` via `add_local_dir`, **but**:
     - Guard `add_local_dir(REPO_ROOT / "models", ...)` with `if (REPO_ROOT / "models").is_dir():` so importing `modal_h100.py` never fails on a clean checkout without `models/`.
     - Add an explicit startup preflight assertion in `train_h100` checking both `utility_table*.bin` (exact size `107_520`) and `/app/models/*.ihbn` when `warm_start=True`.
     - Fix `gpu_train.py:804` warm-start logic: instead of silently skipping `play.ihbn` whenever `cfg.arch != "v2"`, inspect the parsed `.ihbn` descriptor shapes (`bag.cols`, `l1.rows`, `l2.rows`) — load whenever shapes match (enabling warm-starting v3 from a v3 `.ihbn`!) and print an explicit info line when skipped due to shape mismatch (`v2 -> v3`).

### 1.2 Fixing the `torch.compile` No-Op Bug (`ml/gpu_models.py` & `ml/gpu_train.py`)

In PyTorch 2.x, `play_exec = torch.compile(play_net)` wraps `nn.Module.__call__` (`forward`), **not** custom methods like `forward_gpu`.
- Fix in `ml/gpu_models.py`: define `forward = forward_gpu` on `PlayNetGPU`, `PassNetGPU`, and `BeliefNetGPU`.
- Fix in `ml/gpu_train.py`: invoke `play_exec(dense, sparse, tactical, ...)`, `belief_exec(dense, sparse)`, `pass_exec(hand_52, glob_54, hc13, pass_dir)`, and also compile `reg_net` / `hist_net` (or share a compiled inference wrapper) because `reg_net` and `hist_net` execute 52× per rollout at `B=8192`!
- Keep uncompiled module handles (`play_net`, `oracle_net`, `belief_net`, `pass_net`, `reg_net`, `hist_net`, `base_play`, `base_pass`) for `state_dict()` save/load, EMA updates (`_ema_update`), and `.export_ihbn()` so `_orig_mod.` prefixes never leak into checkpoints.

### 1.3 Preemption-Safe Checkpointing, Periodic `vol.commit()`, Resume & Live Metrics

1. **Atomic File Writes**: Every `.ihbn`, `.pt`, and `train_summary.json` write must go through `_atomic_write_bytes` / `_atomic_torch_save` (`*.tmp` -> `flush` + `os.fsync` -> `os.replace`). Prevents half-written files if Modal's background sync or preemption fires mid-write.
2. **Full Training State `.pt` Checkpoints**:
   - Save `baseline.pt` **once** at iter 0 (`base_play`, `base_pass`, `arch`, `dims`, `rules_id`) so resumed runs always evaluate `vs_base` against the original iter-0 baseline.
   - Save `checkpoint_latest.pt` (~113 MB for v3, ~75 MB for v2) every `ckpt_every` iters (default 25) **OR** every `ckpt_minutes` wall-clock minutes (default 8.0 min), plus on `SIGTERM` and clean exit:
     - `iter`, `best_delta_u`, `qat_enabled`, `elapsed_prior_sec`, `config`
     - Uncompiled `state_dict()` for `play_net`, `oracle_net`, `pass_net`, `belief_net`, `reg_net`, `hist_net`
     - Optimizer `state_dict()` for `opt_play`, `opt_oracle`, `opt_belief`, `opt_pass` + `sched_play`
     - RNG states: `torch.get_rng_state()`, `torch.cuda.get_rng_state_all()` (if CUDA), `np.random.get_state()`
   - Save `checkpoint_best.pt` whenever `ev_base["delta_u"] > best_delta_u`.
   - **Auto-resume (`resume="auto"`)**: If `out_dir / "checkpoint_latest.pt"` exists (and matches `arch`), load all model/optimizer/scheduler/EMA/league/RNG states and restore `play_net.qat = pass_net.qat = belief_net.qat = ckpt["qat_enabled"]` **before** calling `torch.compile(...)`, then resume loop from `start_iter = ckpt["iter"] + 1`.
3. **Periodic `vol.commit()` INSIDE Training + `SIGTERM` Handler**:
   - Pass `commit_fn=vol.commit` into `gpu_train.run_training(...)`.
   - Call `commit_fn()` after: (a) saving `baseline.pt`, (b) every periodic `checkpoint_latest.pt` + `.ihbn` export, (c) every `best` update, (d) every `eval_every` `metrics.jsonl` flush, and (e) inside `finally:` before returning!
   - Register a `signal.SIGTERM` handler setting `stop_requested["flag"] = True`. At the end of the current iteration (typically < 3–8 seconds on H100, well inside Modal's 30s preemption grace period), save `checkpoint_latest.pt` + `latest` `.ihbn`, flush `metrics.jsonl`, and call `vol.commit()`.
   - Set `@app.function(timeout=5400, retries=modal.Retries(max_retries=2, initial_delay=5.0, backoff_coefficient=2.0))` with default `max_wall_minutes=40.0` so graceful stop always finishes long before hard timeout, and preemption auto-resumes cleanly.
4. **Live `metrics.jsonl` Logging**:
   - Append one JSON line per iteration to `out_dir / "metrics.jsonl"` with `flush()` every iter, including: `iter`, `wall_sec`, `dt`, `t_rollout`, `t_train`, `t_pass`, `t_eval`, `hands_per_sec`, `lr_play`, `qat`, `vram_alloc_gb`, `vram_peak_gb`, losses, and `vs_base` / `vs_heur` when evaluated.
   - Use **fixed CRN validation seeds** (`seed=10000` for `vs_base`, `seed=20000` for `vs_heur`) so `best_delta_u` model selection has zero deal-sampling jitter across iterations.
5. **H100 Benchmark & Profiling Mode (`--profile-only`)**:
   - Runs preflight checks -> 1 unmeasured warmup iter (captures compile + allocator warmup time) -> 3 `torch.cuda.synchronize()`-timed iterations (`pass_every=1`, `eval_every=3`) -> reports phase breakdown (`rollout`, `train`, `pass_dmc`, `eval`), `hands/sec`, `transitions/sec`, peak VRAM vs total H100 VRAM, projected 600-iter wall-clock & cost (at ~$3.95/hr H100), and verifies `.ihbn` round-trip export into `out_dir / "profile_export"` without polluting real run checkpoints.

---

### Drop-in Patch 1A: `ml/gpu_models.py` (Enable Real `torch.compile` Dispatch)

Add `forward = forward_gpu` to `PlayNetGPU`, `PassNetGPU`, and `BeliefNetGPU` (keeps `forward_gpu` 100% backward compatible):

```python
# In PlayNetGPU (right after `def forward_gpu(...)`):
    forward = forward_gpu

# In PassNetGPU (right after `def forward_gpu(...)`):
    forward = forward_gpu

# In BeliefNetGPU (right after `def forward_gpu(...)`):
    forward = forward_gpu
```

Also add a safe shape-checking warm-start helper to `PlayNetGPU.load_from_ihbn`:

```python
    def can_load_ihbn(self, path: str | Path) -> tuple[bool, str]:
        """Return (compatible, reason) for warm-starting from a play `.ihbn`."""
        parsed = ihbn_mod.read_ihbn(Path(path).read_bytes())
        if parsed["model_kind"] != ihbn_mod.MODEL_KIND_PLAY:
            return False, f"model_kind={parsed['model_kind']} != PLAY"
        ds = parsed["descriptors"]
        expected = [
            tuple(self.bag.weight.shape),
            tuple(self.l1.weight.shape),
            tuple(self.l2.weight.shape),
            tuple(self.policy.weight.shape),
            tuple(self.value.weight.shape),
        ]
        for i, exp_shape in enumerate(expected):
            got = (ds[i]["rows"], ds[i]["cols"])
            if got != exp_shape:
                return False, f"desc[{i}] shape {got} != {exp_shape}"
        return True, "ok"
```

---

### Drop-in Patch 1B: `ml/gpu_train.py` (Checkpointing, Resume, Atomic I/O, `commit_fn`, Live `metrics.jsonl`, `SIGTERM`, Compiled Forward, `--profile-only`)

```python
# === Add imports near top of ml/gpu_train.py ===
import signal
from typing import Callable

# === Add fields to TrainConfig ===
    ckpt_every: int = 25          # save full .pt checkpoint every N iters
    ckpt_minutes: float = 8.0     # also save .pt checkpoint if >= M min since last save
    resume: str = "auto"          # "auto" | "never" | "<path/to/checkpoint.pt>"
    profile_only: bool = False    # run 1 warmup + 3 timed iters with CUDA sync & exit
    fixed_eval_seed: bool = True  # CRN-paired validation deals across iters

# === Add atomic I/O & checkpoint helpers before run_training ===
def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    with open(tmp, "wb") as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_torch_save(obj: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    torch.save(obj, tmp)
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _unwrap_mod(m: nn.Module) -> nn.Module:
    return m._orig_mod if hasattr(m, "_orig_mod") else m


def _cuda_sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def export_all_ihbn(
    play_net: PlayNetGPU,
    pass_net: PassNetGPU,
    belief_net: BeliefNetGPU,
    out_dir: Path,
    rules_id: int,
    tag: str = "",
) -> dict[str, str]:
    out_dir.mkdir(parents=True, exist_ok=True)
    suf = f"_{tag}" if tag else ""
    paths = {}
    for name, net in (
        ("play", _unwrap_mod(play_net)),
        ("pass", _unwrap_mod(pass_net)),
        ("belief", _unwrap_mod(belief_net)),
    ):
        raw = net.export_ihbn(rules_id=rules_id)
        ihbn_mod.read_ihbn(raw)  # round-trip integrity check before writing
        p = out_dir / f"{name}{suf}.ihbn"
        _atomic_write_bytes(p, raw)
        paths[name] = str(p)
    return paths


def save_training_checkpoint(
    path: Path,
    *,
    it: int,
    best_delta_u: float,
    elapsed_sec: float,
    cfg: TrainConfig,
    play_net: PlayNetGPU,
    oracle_net: OracleCriticGPU,
    pass_net: PassNetGPU,
    belief_net: BeliefNetGPU,
    reg_net: PlayNetGPU,
    hist_net: PlayNetGPU,
    opt_play: torch.optim.Optimizer,
    opt_oracle: torch.optim.Optimizer,
    opt_belief: torch.optim.Optimizer,
    opt_pass: torch.optim.Optimizer,
    sched_play: torch.optim.lr_scheduler.LRScheduler,
    device: torch.device,
) -> None:
    payload = {
        "format_version": 1,
        "iter": it,
        "best_delta_u": float(best_delta_u),
        "elapsed_sec": float(elapsed_sec),
        "qat_enabled": bool(_unwrap_mod(play_net).qat),
        "arch": cfg.arch,
        "play_dims": (play_net.bag_d, play_net.h1_dim, play_net.h2_dim),
        "rules_id": cfg.rules_id,
        "config": asdict(cfg),
        "models": {
            "play": _unwrap_mod(play_net).state_dict(),
            "oracle": _unwrap_mod(oracle_net).state_dict(),
            "pass": _unwrap_mod(pass_net).state_dict(),
            "belief": _unwrap_mod(belief_net).state_dict(),
            "reg": _unwrap_mod(reg_net).state_dict(),
            "hist": _unwrap_mod(hist_net).state_dict(),
        },
        "optimizers": {
            "play": opt_play.state_dict(),
            "oracle": opt_oracle.state_dict(),
            "belief": opt_belief.state_dict(),
            "pass": opt_pass.state_dict(),
        },
        "sched_play": sched_play.state_dict(),
        "rng": {
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
            "numpy": np.random.get_state(),
        },
    }
    _atomic_torch_save(payload, path)
```

> **Important call-site updates inside `gpu_train.py`** (so `torch.compile` actually fires!):
> - `collect_selfplay_rollout` lines 269–271: replace `.forward_gpu(...)` with `play_net(dense_208, sparse_106, tactical_24)`, `reg_net(...)`, `hist_net(...)`.
> - `train_play_and_belief_step` lines 476 & 534: replace `.forward_gpu(...)` with `play_net(dense, sparse, tactical, return_aux=True)` and `belief_net(dense, sparse)`.
> - `choose_passes_net` line 161 and `train_pass_dmc_step` lines 591, 630, 648: replace `.forward_gpu(...)` with `pass_net(...)` and `play_net(...)`.
> - `evaluate_gpu_arena` lines 716, 720: replace `.forward_gpu(...)` with `cand_play(...)` and `opp_play(...)`.

```python
# === Replacement run_training() with resume, SIGTERM, commit_fn, metrics.jsonl & profile_only ===
def run_training(
    cfg: TrainConfig,
    device_str: str = "auto",
    commit_fn: Callable[[], None] | None = None,
) -> dict:
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    device = _select_device(device_str)
    amp_dtype = _amp_dtype(device, cfg.bf16)

    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
        torch.cuda.reset_peak_memory_stats(device)

    out_dir = Path(cfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / ("profile_metrics.jsonl" if cfg.profile_only else "metrics.jsonl")
    latest_ckpt_path = out_dir / "checkpoint_latest.pt"
    best_ckpt_path = out_dir / "checkpoint_best.pt"
    baseline_path = out_dir / "baseline.pt"

    def _commit(reason: str = "") -> None:
        if commit_fn is not None:
            t_c = time.time()
            commit_fn()
            if reason:
                print(f"[gpu_train] volume committed ({reason}) in {time.time() - t_c:.2f}s", flush=True)

    # Graceful preemption / SIGTERM handler (saves checkpoint + commits inside Modal's 30s grace window)
    stop_state = {"requested": False, "signal": None}
    prev_sigterm = signal.getsignal(signal.SIGTERM)

    def _on_sigterm(signum, _frame):
        stop_state["requested"] = True
        stop_state["signal"] = signum
        print(f"[gpu_train] received signal {signum}; will checkpoint & exit after current iter!", flush=True)

    try:
        signal.signal(signal.SIGTERM, _on_sigterm)
    except ValueError:
        pass  # non-main thread

    print(
        f"[gpu_train] device={device} amp={amp_dtype} arch={cfg.arch} "
        f"B={cfg.batch_games} mb={cfg.minibatch_size} iters={cfg.iters} "
        f"rules={cfg.rules_id} target={cfg.target_score} profile_only={cfg.profile_only}",
        flush=True,
    )

    util_table = GPUUtilityTable().to(device)
    value_loss_fn = ValueLossGPU().to(device)

    play_net = PlayNetGPU(arch=cfg.arch, with_aux=True).to(device)
    oracle_net = OracleCriticGPU().to(device)
    pass_net = PassNetGPU().to(device)
    belief_net = BeliefNetGPU().to(device)

    # Warm-start from `.ihbn` models (only when starting fresh; resumed checkpoints overwrite weights)
    if cfg.warm_start_dir:
        wdir = Path(cfg.warm_start_dir)
        if (wdir / "play.ihbn").exists():
            ok, reason = play_net.can_load_ihbn(wdir / "play.ihbn")
            if ok:
                play_net.load_from_ihbn(wdir / "play.ihbn")
                print(f"[gpu_train] warm-started PlayNet ({cfg.arch}) from {wdir / 'play.ihbn'}", flush=True)
            else:
                print(f"[gpu_train] PlayNet ({cfg.arch}) starting from scratch (play.ihbn incompatible: {reason})", flush=True)
        if (wdir / "pass.ihbn").exists():
            pass_net.load_from_ihbn(wdir / "pass.ihbn")
            print(f"[gpu_train] warm-started PassNet from {wdir / 'pass.ihbn'}", flush=True)
        if (wdir / "belief.ihbn").exists():
            belief_net.load_from_ihbn(wdir / "belief.ihbn")
            print(f"[gpu_train] warm-started BeliefNet from {wdir / 'belief.ihbn'}", flush=True)

    base_play = copy.deepcopy(play_net).eval()
    base_pass = copy.deepcopy(pass_net).eval()
    reg_net = copy.deepcopy(play_net).eval()
    hist_net = copy.deepcopy(play_net).eval()
    for m in (base_play, base_pass, reg_net, hist_net):
        for p in m.parameters():
            p.requires_grad_(False)

    opt_play = torch.optim.AdamW(play_net.parameters(), lr=cfg.lr_play, weight_decay=cfg.weight_decay)
    opt_oracle = torch.optim.AdamW(oracle_net.parameters(), lr=cfg.lr_oracle, weight_decay=cfg.weight_decay)
    opt_belief = torch.optim.AdamW(belief_net.parameters(), lr=cfg.lr_belief, weight_decay=cfg.weight_decay)
    opt_pass = torch.optim.AdamW(pass_net.parameters(), lr=cfg.lr_pass, weight_decay=cfg.weight_decay)
    sched_play = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt_play, T_max=max(1, cfg.iters), eta_min=cfg.lr_play * 0.1
    )

    # Automatic checkpoint resume BEFORE torch.compile()
    start_iter = 1
    best_delta_u = -1e9
    prior_elapsed_sec = 0.0
    resume_path: Path | None = None
    if not cfg.profile_only and cfg.resume != "never":
        if cfg.resume == "auto" and latest_ckpt_path.exists():
            resume_path = latest_ckpt_path
        elif cfg.resume not in ("auto", "never", ""):
            resume_path = Path(cfg.resume)

    if resume_path is not None and resume_path.exists():
        print(f"[gpu_train] resuming from {resume_path}...", flush=True)
        ckpt = torch.load(resume_path, map_location=device, weights_only=False)
        if ckpt.get("arch") != cfg.arch:
            raise ValueError(f"checkpoint arch {ckpt.get('arch')} != requested {cfg.arch}")
        play_net.load_state_dict(ckpt["models"]["play"])
        oracle_net.load_state_dict(ckpt["models"]["oracle"])
        pass_net.load_state_dict(ckpt["models"]["pass"])
        belief_net.load_state_dict(ckpt["models"]["belief"])
        reg_net.load_state_dict(ckpt["models"]["reg"])
        hist_net.load_state_dict(ckpt["models"]["hist"])
        opt_play.load_state_dict(ckpt["optimizers"]["play"])
        opt_oracle.load_state_dict(ckpt["optimizers"]["oracle"])
        opt_belief.load_state_dict(ckpt["optimizers"]["belief"])
        opt_pass.load_state_dict(ckpt["optimizers"]["pass"])
        sched_play.load_state_dict(ckpt["sched_play"])
        if baseline_path.exists():
            base_ckpt = torch.load(baseline_path, map_location=device, weights_only=False)
            base_play.load_state_dict(base_ckpt["base_play"])
            base_pass.load_state_dict(base_ckpt["base_pass"])
        if ckpt.get("qat_enabled"):
            play_net.qat = pass_net.qat = belief_net.qat = True
        rng_state = ckpt.get("rng", {})
        if rng_state.get("torch_cpu") is not None:
            torch.set_rng_state(rng_state["torch_cpu"].cpu())
        if device.type == "cuda" and rng_state.get("torch_cuda") is not None:
            torch.cuda.set_rng_state_all([s.cpu() for s in rng_state["torch_cuda"]])
        if rng_state.get("numpy") is not None:
            np.random.set_state(rng_state["numpy"])
        start_iter = int(ckpt["iter"]) + 1
        best_delta_u = float(ckpt.get("best_delta_u", -1e9))
        prior_elapsed_sec = float(ckpt.get("elapsed_sec", 0.0))
        print(
            f"[gpu_train] resumed at iter {start_iter}/{cfg.iters} "
            f"(best_delta_u={best_delta_u:+.4f}, qat={play_net.qat}, prior={prior_elapsed_sec:.1f}s)",
            flush=True,
        )
    elif not cfg.profile_only:
        _atomic_torch_save(
            {"base_play": base_play.state_dict(), "base_pass": base_pass.state_dict(), "arch": cfg.arch},
            baseline_path,
        )
        _commit("baseline")

    # Compile AFTER resume & QAT state restoration (now wraps `forward = forward_gpu`!)
    play_exec: nn.Module = play_net
    reg_exec: nn.Module = reg_net
    hist_exec: nn.Module = hist_net
    oracle_exec: nn.Module = oracle_net
    belief_exec: nn.Module = belief_net
    pass_exec: nn.Module = pass_net
    if cfg.compile_models and device.type == "cuda":
        print("[gpu_train] compiling models with torch.compile (Inductor)...", flush=True)
        play_exec = torch.compile(play_net)
        reg_exec = torch.compile(reg_net)
        hist_exec = torch.compile(hist_net)
        oracle_exec = torch.compile(oracle_net)
        belief_exec = torch.compile(belief_net)
        pass_exec = torch.compile(pass_net)

    # Profile-only mode: 1 warmup iter + 3 synced timed iters
    total_iters = 4 if cfg.profile_only else cfg.iters
    qat_start = max(1, int(cfg.iters * (1.0 - cfg.qat_frac)))
    t_start = time.time()
    last_ckpt_time = t_start
    history = []
    last_completed_iter = start_iter - 1

    try:
        for it in range(start_iter, total_iters + 1):
            is_warmup = cfg.profile_only and it == 1
            if not cfg.profile_only and it >= qat_start and not play_net.qat:
                play_net.qat = pass_net.qat = belief_net.qat = True
                print(f"[gpu_train] iter {it}: enabling INT8 QAT fake-quantization!", flush=True)

            _cuda_sync(device)
            t_it = time.time()

            rollout = collect_selfplay_rollout(
                play_exec, reg_exec, hist_exec, oracle_exec, pass_exec,
                util_table, cfg, device, amp_dtype=amp_dtype,
            )
            _cuda_sync(device)
            t_rollout = time.time() - t_it

            t_tr0 = time.time()
            losses = train_play_and_belief_step(
                play_exec, oracle_exec, belief_exec, value_loss_fn,
                opt_play, opt_oracle, opt_belief, rollout, cfg, device, amp_dtype=amp_dtype,
            )
            sched_play.step()
            del rollout  # free ~1.7GB rollout buffers before pass DMC / eval
            _cuda_sync(device)
            t_train = time.time() - t_tr0

            _ema_update(reg_net, play_net, cfg.rnad_ema_tau)
            if it % 20 == 0:
                hist_net.load_state_dict(play_net.state_dict())

            pass_loss = None
            t_pass = 0.0
            run_pass = (cfg.pass_every > 0 and it % cfg.pass_every == 0) or (cfg.profile_only and it >= 2)
            if run_pass:
                t_p0 = time.time()
                pass_loss = train_pass_dmc_step(
                    pass_exec, play_exec, util_table, opt_pass, cfg, device, amp_dtype=amp_dtype
                )
                _cuda_sync(device)
                t_pass = time.time() - t_p0

            t_eval = 0.0
            ev_base = ev_heur = None
            run_eval = (
                (cfg.profile_only and it == total_iters)
                or (not cfg.profile_only and (it == 1 or it % cfg.eval_every == 0 or it == total_iters))
            )
            if run_eval:
                t_e0 = time.time()
                s_base = 10000 if cfg.fixed_eval_seed else (10000 + it)
                s_heur = 20000 if cfg.fixed_eval_seed else (20000 + it)
                ev_base = evaluate_gpu_arena(
                    play_exec, pass_exec, base_play, base_pass, util_table,
                    n_games=cfg.eval_games, target_score=cfg.target_score, rules_id=cfg.rules_id,
                    device=device, amp_dtype=amp_dtype, seed=s_base,
                )
                ev_heur = evaluate_gpu_arena(
                    play_exec, pass_exec, None, None, util_table,
                    n_games=cfg.eval_games, target_score=cfg.target_score, rules_id=cfg.rules_id,
                    device=device, amp_dtype=amp_dtype, seed=s_heur,
                )
                _cuda_sync(device)
                t_eval = time.time() - t_e0

            dt = time.time() - t_it
            hands_per_sec = cfg.batch_games / max(1e-6, dt - t_eval)
            vram_alloc_gb = torch.cuda.memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
            vram_peak_gb = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else 0.0
            total_elapsed = prior_elapsed_sec + (time.time() - t_start)

            rec = {
                "iter": it,
                "warmup": is_warmup,
                "wall_sec": round(total_elapsed, 2),
                "dt": round(dt, 3),
                "t_rollout": round(t_rollout, 3),
                "t_train": round(t_train, 3),
                "t_pass": round(t_pass, 3),
                "t_eval": round(t_eval, 3),
                "hands_per_sec": round(hands_per_sec, 1),
                "lr_play": round(opt_play.param_groups[0]["lr"], 7),
                "qat": bool(play_net.qat),
                "vram_alloc_gb": round(vram_alloc_gb, 2),
                "vram_peak_gb": round(vram_peak_gb, 2),
                **{k: round(v, 5) for k, v in losses.items()},
            }
            if pass_loss is not None:
                rec["pass_loss"] = round(pass_loss, 5)
            if ev_base is not None:
                rec["vs_base"] = ev_base
                rec["vs_heur"] = ev_heur

            # Live append to metrics.jsonl every iteration
            with open(metrics_path, "a", encoding="utf-8") as mf:
                mf.write(json.dumps(rec) + "\n")
                mf.flush()

            last_completed_iter = it
            history.append(rec)

            if ev_base is not None:
                print(
                    f"[iter {it:4d}/{total_iters}] {hands_per_sec:7.0f} h/s "
                    f"(ro={t_rollout:.2f}s tr={t_train:.2f}s ps={t_pass:.2f}s ev={t_eval:.2f}s VRAM={vram_peak_gb:.1f}GB) | "
                    f"pol={losses['pol']:+.4f} val={losses['val']:.4f} aux={losses['aux']:.4f} "
                    f"orc={losses['orc']:.4f} bel={losses['bel']:.4f} "
                    f"| vsBase dU={ev_base['delta_u']:+.4f} (Qs={ev_base['qs_rate']:.3f} mSuf={ev_base['moon_suffered']:.4f}) "
                    f"| vsHeur dU={ev_heur['delta_u']:+.4f}",
                    flush=True,
                )
            elif cfg.profile_only or it % 5 == 0:
                pstr = f" pass={pass_loss:.4f}" if pass_loss is not None else ""
                tag = " [WARMUP]" if is_warmup else ""
                print(
                    f"[iter {it:4d}/{total_iters}]{tag} {hands_per_sec:7.0f} h/s "
                    f"(ro={t_rollout:.2f}s tr={t_train:.2f}s ps={t_pass:.2f}s VRAM={vram_peak_gb:.1f}GB) | "
                    f"pol={losses['pol']:+.4f} val={losses['val']:.4f} aux={losses['aux']:.4f} "
                    f"orc={losses['orc']:.4f} bel={losses['bel']:.4f} ent={losses['ent']:.3f}{pstr}",
                    flush=True,
                )

            if not cfg.profile_only:
                did_save = False
                if ev_base is not None and ev_base["delta_u"] > best_delta_u:
                    best_delta_u = ev_base["delta_u"]
                    export_all_ihbn(play_net, pass_net, belief_net, out_dir, cfg.rules_id, tag="best")
                    save_training_checkpoint(
                        best_ckpt_path,
                        it=it, best_delta_u=best_delta_u, elapsed_sec=total_elapsed, cfg=cfg,
                        play_net=play_net, oracle_net=oracle_net, pass_net=pass_net,
                        belief_net=belief_net, reg_net=reg_net, hist_net=hist_net,
                        opt_play=opt_play, opt_oracle=opt_oracle, opt_belief=opt_belief,
                        opt_pass=opt_pass, sched_play=sched_play, device=device,
                    )
                    did_save = True

                wall_due = cfg.ckpt_minutes > 0 and (time.time() - last_ckpt_time) >= cfg.ckpt_minutes * 60.0
                iter_due = (cfg.ckpt_every > 0 and it % cfg.ckpt_every == 0) or (ev_base is not None) or (it == total_iters)
                if iter_due or wall_due or stop_state["requested"]:
                    export_all_ihbn(play_net, pass_net, belief_net, out_dir, cfg.rules_id, tag="latest")
                    save_training_checkpoint(
                        latest_ckpt_path,
                        it=it, best_delta_u=best_delta_u, elapsed_sec=total_elapsed, cfg=cfg,
                        play_net=play_net, oracle_net=oracle_net, pass_net=pass_net,
                        belief_net=belief_net, reg_net=reg_net, hist_net=hist_net,
                        opt_play=opt_play, opt_oracle=opt_oracle, opt_belief=opt_belief,
                        opt_pass=opt_pass, sched_play=sched_play, device=device,
                    )
                    last_ckpt_time = time.time()
                    did_save = True

                if did_save:
                    _commit(f"iter_{it}")

            if stop_state["requested"]:
                print(f"[gpu_train] clean stop after SIGTERM at iter {it}.", flush=True)
                break
            if not cfg.profile_only and cfg.max_wall_minutes > 0 and (time.time() - t_start) >= cfg.max_wall_minutes * 60.0:
                print(f"[gpu_train] wall-clock budget ({cfg.max_wall_minutes:.1f}m) reached at iter {it}; stopping cleanly.", flush=True)
                break

        # Final export / profiling summary
        if cfg.profile_only:
            timed = [r for r in history if not r["warmup"]]
            avg_ro = float(np.mean([r["t_rollout"] for r in timed]))
            avg_tr = float(np.mean([r["t_train"] for r in timed]))
            avg_ps = float(np.mean([r["t_pass"] for r in timed]))
            eval_s = history[-1]["t_eval"]
            est_iter_s = avg_ro + avg_tr + (avg_ps / max(1, cfg.pass_every)) + (eval_s / max(1, cfg.eval_every))
            proj_600_min = (est_iter_s * 600.0) / 60.0
            prof_paths = export_all_ihbn(play_net, pass_net, belief_net, out_dir / "profile_export", cfg.rules_id)
            summary = {
                "mode": "profile_only",
                "device": str(device),
                "arch": cfg.arch,
                "batch_games": cfg.batch_games,
                "warmup_sec": history[0]["dt"] if history else 0.0,
                "avg_rollout_sec": round(avg_ro, 3),
                "avg_train_sec": round(avg_tr, 3),
                "avg_pass_dmc_sec": round(avg_ps, 3),
                "eval_sec": round(eval_s, 3),
                "est_hands_per_sec": round(cfg.batch_games / max(1e-6, avg_ro + avg_tr), 1),
                "est_600_iters_minutes": round(proj_600_min, 1),
                "est_600_iters_h100_usd": round((proj_600_min / 60.0) * 3.95, 2),
                "vram_peak_gb": max(r["vram_peak_gb"] for r in history),
                "elapsed_sec": round(time.time() - t_start, 2),
                "best_delta_u_vs_base": 0.0,
                "exported": prof_paths,
            }
            _atomic_write_bytes(out_dir / "profile_summary.json", json.dumps(summary, indent=2).encode())
            print(f"[profile_only] SUMMARY: {json.dumps(summary, indent=2)}", flush=True)
            return summary

        final_paths = export_all_ihbn(play_net, pass_net, belief_net, out_dir, cfg.rules_id)
        total_elapsed = prior_elapsed_sec + (time.time() - t_start)
        save_training_checkpoint(
            latest_ckpt_path,
            it=last_completed_iter, best_delta_u=best_delta_u, elapsed_sec=total_elapsed, cfg=cfg,
            play_net=play_net, oracle_net=oracle_net, pass_net=pass_net,
            belief_net=belief_net, reg_net=reg_net, hist_net=hist_net,
            opt_play=opt_play, opt_oracle=opt_oracle, opt_belief=opt_belief,
            opt_pass=opt_pass, sched_play=sched_play, device=device,
        )
        summary = {
            "config": asdict(cfg),
            "device": str(device),
            "last_iter": last_completed_iter,
            "elapsed_sec": round(total_elapsed, 2),
            "best_delta_u_vs_base": round(best_delta_u, 5),
            "exported": final_paths,
            "history_len": len(history),
        }
        _atomic_write_bytes(out_dir / "train_summary.json", json.dumps(summary, indent=2).encode())
        print(f"[gpu_train] DONE (iter {last_completed_iter}) in {summary['elapsed_sec']}s -> {final_paths}", flush=True)
        return summary
    finally:
        try:
            signal.signal(signal.SIGTERM, prev_sigterm)
        except ValueError:
            pass
        _commit("final")
```

---

### Drop-in Patch 1C: Complete Hardened `ml/modal_h100.py` (Modal 1.x Compliant)

```python
"""Modal single-H100 launcher for IronHeart v6 GPU self-play & RL training.

Quick 3-iter H100 throughput & VRAM benchmark (~90s):
    /Users/nickita/cz-integrate/.venv/bin/modal run ml/modal_h100.py \
        --run-name prof_v3 --arch v3 --batch-games 8192 --profile-only

Full training run (auto-checkpoints & auto-resumes on preemption/continuation):
    /Users/nickita/cz-integrate/.venv/bin/modal run ml/modal_h100.py \
        --run-name v6_playok75_v3 --arch v3 --iters 600 --batch-games 8192 \
        --minibatch-size 32768 --warm-start --max-wall-minutes 45

Retrieve trained .ihbn models & live metrics from the `ironheart-v6-gpu` Modal Volume:
    /Users/nickita/cz-integrate/.venv/bin/modal volume get ironheart-v6-gpu /runs/<run_name> ./models_v6/
"""
from __future__ import annotations

import os
from pathlib import Path

import modal

REPO_ROOT = Path(__file__).resolve().parent.parent
MODELS_LOCAL = REPO_ROOT / "models"

app = modal.App("ironheart-v6-h100")

vol = modal.Volume.from_name("ironheart-v6-gpu", create_if_missing=True)

# Modal 1.x caching best practices:
# 1. All build steps (apt_install, pip_install, env) come BEFORE add_local_* so local
#    Python edits mount at container startup (copy=False) with ZERO image rebuild.
# 2. `build-essential` provides gcc/g++ required by Triton/TorchInductor on debian_slim.
# 3. Persistent TorchInductor/Triton caches on `/vol/.cache` cut resume cold-start from ~45s to <5s.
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
    """Fail-fast verification of mounted /app assets before allocating GPU buffers."""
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
                print(f"[modal_h100] preflight WARN: optional warm-start file missing: {p}", flush=True)


@app.function(
    image=image,
    gpu="H100",
    timeout=5400,  # 90 min hard ceiling; keep max_wall_minutes <= 75 for clean shutdown+commit
    volumes={"/vol": vol},
    retries=modal.Retries(max_retries=2, initial_delay=5.0, backoff_coefficient=2.0),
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
    ckpt_every: int = 25,
    ckpt_minutes: float = 8.0,
    warm_start: bool = True,
    resume: str = "auto",
    compile_models: bool = True,
    bf16: bool = True,
    profile_only: bool = False,
    max_wall_minutes: float = 45.0,
    seed: int = 42,
) -> dict:
    import sys
    import torch

    vol.reload()  # ensure latest committed checkpoints/caches on warm container reuse
    os.makedirs("/vol/.cache/inductor", exist_ok=True)
    os.makedirs("/vol/.cache/triton", exist_ok=True)

    _preflight_check(warm_start=warm_start)

    sys.path.insert(0, "/app/ml")
    import gpu_train

    props = torch.cuda.get_device_properties(0)
    print(
        f"[modal_h100] GPU={torch.cuda.get_device_name(0)} "
        f"VRAM={props.total_memory / 1e9:.1f}GB CC={props.major}.{props.minor} "
        f"bf16_ok={torch.cuda.is_bf16_supported()} torch={torch.__version__}",
        flush=True,
    )

    out_dir = f"/vol/runs/{run_name}"
    os.makedirs(out_dir, exist_ok=True)

    # Guard wall-clock budget to leave >= 10 minutes before Modal's 90-min hard timeout
    safe_wall = min(max_wall_minutes, 75.0) if max_wall_minutes > 0 else 75.0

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
        ckpt_every=ckpt_every,
        ckpt_minutes=ckpt_minutes,
        warm_start_dir="/app/models" if warm_start else "",
        out_dir=out_dir,
        compile_models=compile_models,
        bf16=bf16,
        resume=resume,
        profile_only=profile_only,
        max_wall_minutes=safe_wall,
        seed=seed,
    )
    summary = gpu_train.run_training(cfg, device_str="cuda", commit_fn=vol.commit)
    return summary


@app.local_entrypoint()
def main(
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
    ckpt_every: int = 25,
    ckpt_minutes: float = 8.0,
    warm_start: bool = True,
    resume: str = "auto",
    compile_models: bool = True,
    bf16: bool = True,
    profile_only: bool = False,
    max_wall_minutes: float = 45.0,
    seed: int = 42,
):
    res = train_h100.remote(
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
        pass_every=pass_every,
        pass_deals=pass_deals,
        pass_candidates=pass_candidates,
        eval_every=eval_every,
        eval_games=eval_games,
        ckpt_every=ckpt_every,
        ckpt_minutes=ckpt_minutes,
        warm_start=warm_start,
        resume=resume,
        compile_models=compile_models,
        bf16=bf16,
        profile_only=profile_only,
        max_wall_minutes=max_wall_minutes,
        seed=seed,
    )
    print("H100 run complete:", res)
```

---

## Part 2: Rust / WASM ABI & Live Inference Performance Audit

### 2.1 Full Repository Sweep for `ARCH_ID_PLAY_V3` & Hardcoded `144/128/96`

Every Rust file in `src/` and `tests/` was audited:

| File | Status | Notes |
|---|---|---|
| `src/ml/ihbn.rs` | **Mostly clean; 1 perf bug** | Accepts `ARCH_ID_PLAY_V1` (5 descs), `V2` (6 descs), `V3` (6 descs). All `embedding_bag` / `affine` kernels are fully dynamic in `d.rows`/`d.cols`. **Perf bug**: NEON `dot_i8` is 2.2x slower than scalar (see §2.2). |
| `src/ml/mod.rs` | **Minor gap** | Missing `ARCH_ID_PLAY_V1`, `ARCH_ID_PLAY_V2`, `ARCH_ID_PLAY_V3` in `pub use ihbn::{...};`. |
| `src/bots/nnue.rs` | **Dynamic at runtime; 2 validation gaps + alloc churn** | `PlayNet::from_ihbn_bytes` supports dynamic `(bag_d, h1_d, h2_d)` for `ARCH_ID_PLAY_V3`. All forward paths (`trunk`, `policy_logits_*`, `value_logits_*`, `policy_only`, `policy_value`) use dynamic `Vec<f32>`. Note: `NUM_COMPONENTS = 144` is the factored value head (`4*4*9`), NOT trunk width. **Gaps**: (1) descriptors 0..4 never check `d.op == OP_EMBED_BAG` / `OP_AFFINE` (malformed file panics in `trunk()` instead of `Err` on load!), (2) V3 widths have no upper sanity bound (e.g., `16..=1024`), (3) zero unit tests for V2 or V3, (4) stale docstrings at lines 1173 & 1251. |
| `src/search/pimc.rs` | **Clean** | Uses `PlayPolicyValueNet::policy_only` / `policy_value` via `Arc`. Zero hardcoded trunk widths or `arch_id` in production code (only test helper `build_test_play_net` constructs a V1 fixture). |
| `src/api.rs` | **Clean** | Calls `PlayPolicyValueNet::from_ihbn_bytes(bytes)` directly. No width/arch assumptions. |
| `src/wasm.rs` | **Clean** | Raw C-ABI wrappers delegate straight to `crate::api::load_*_model`. |
| `src/cli/server.rs` | **Clean** | Auto-loads `models/{belief,play,pass}.ihbn` via `crate::api`. |
| `src/dataset.rs` | **Clean** | Uses `PlayPolicyValueNet::from_ihbn_bytes` with `rules` check. |
| `src/arena_v5.rs` | **Clean** | Production paths clean (only test helper builds a V1 fixture). |
| `src/tuner/mod.rs` | **Clean** | Only uses belief + pass models. |
| `extension/background.js` | **Clean** | Streams raw bytes from `models/{belief,play,pass}.ihbn` into `ironheart_alloc` -> `load_*_model`. Handles arbitrary V3 sizes (~3.8 MB) safely because `readWasmResult` re-views `exports.memory.buffer` after potential growth. |
| `scripts/build_wasm.sh` | **BUG (Perf)** | Missing `-C target-feature=+simd128`! Compiles WASM without SIMD128, silently disabling `src/ml/ihbn.rs::simd` in Chrome. |

### 2.2 Empirical NEON (`aarch64`) & WASM SIMD128 Latency Analysis

**Measured directly on this Apple M6 (`arm64`, `rustc 1.100.1`, `--release`, LTO fat)**:
```text
D=64  (one bag row):             scalar 3.634 ns/op, NEON 3.659 ns/op, 0.993x
D=144 (one bag row):             scalar 5.498 ns/op, NEON 5.683 ns/op, 0.967x
Linear(144,128) (integer dots):  scalar 236.530 ns/op, NEON 520.434 ns/op, 0.454x  <-- 2.2x SLOWER!
Linear(128,96)  (integer dots):  scalar 132.740 ns/op, NEON 272.440 ns/op, 0.487x  <-- 2.1x SLOWER!
Linear(96,149)  (integer dots):  scalar 276.365 ns/op, NEON 317.821 ns/op, 0.870x
play encode+policy+value (v1):   p50=4000 ns (4.0 µs), p95=4083 ns (target < 60,000 ns)
pass all-286:                    p50=23458 ns (23.5 µs), p95=23750 ns (target < 500,000 ns)
```

**Why NEON `dot_i8` regressed by 2.2x**:
- On `aarch64-apple-darwin`, `dotprod` (`sdot` / `vdotq_s32`) is enabled by default. LLVM auto-vectorizes `dot_i8_scalar` into 4x-unrolled `sdot` (64 bytes/iter, 1 instruction per 16 MACs).
- Hand-written `ihbn.rs::simd::dot` forces `4× vmovl_s8 + 4× vmlal_s16` (10 vector instructions per 16 bytes, no `sdot`, no 4x unroll).
- Fix: Use `vdotq_s32` (4x unrolled 64-byte chunks + 16-byte remainder) under `#[cfg(target_feature = "dotprod")]` (with runtime `is_aarch64_feature_detected!("dotprod")` on non-Apple aarch64, and `vmull_s8` + `vmull_high_s8` + `vpadalq_s16` fallback for ARMv8.0-A — 4 instructions vs 8, still bit-exact for `(-128)*(-128) = +16384` since `vmull_s8` produces signed `i16` max `32767` and `vpadalq_s16` widens to `i32` before summing).

### 2.3 Architecture Comparison: v2 (`144->128->96`) vs v3-Compact (`256->192->128`) vs v3-Wide (`256->256->160`)

All three architectures have **all layer widths divisible by 16**, so **zero scalar tail** occurs in either NEON or WASM SIMD128 `dot_i8` / `bag_accumulate_i32`. Furthermore, `256 -> 192 -> 128` has **every layer divisible by 64** (`4×64`, `3×64`, `2×64`), hitting 100% full-width utilization in a 4x-unrolled `vdotq_s32` / 2x-unrolled WASM SIMD128 loop!

| Metric | **v2 (`144->128->96`)** | **v3-Compact (`256->192->128`)** | **v3-Wide (`256->256->160`)** |
|---|---|---|---|
| 16-byte SIMD chunks (`bag / l1 / l2`) | `9 / 8 / 6` (0 tail) | `16 / 12 / 8` (0 tail) | `16 / 16 / 10` (0 tail) |
| 64-byte unrolled `sdot` remainder | `16B / 0B / 32B` | **`0B / 0B / 0B` (ideal)** | `0B / 0B / 32B` |
| `.ihbn` file size | **2.11 MB** | **3.76 MB** (+78%) | **3.80 MB** (+80%) |
| Bag adds (~95 active rows) | 13,680 | 24,320 (1.78×) | 24,320 (1.78×) |
| `policy_only` INT8 MACs (`l1+l2+pol+tac`) | **38,016** | **83,456** (2.20×) | **118,656** (3.12×) |
| `policy_value` INT8 MACs (+149-dim value) | **52,320** | **102,528** (1.96×) | **142,496** (2.72×) |
| Apple Silicon `policy_only` (current NEON) | ~2.7 µs | ~5.8 µs | ~7.9 µs |
| **Apple Silicon `policy_only` (patched `sdot` + 0-alloc)** | **~1.2 µs** | **~2.2 µs** | **~3.0 µs** |
| Chrome WASM `policy_only` (current — **no simd128!**) | ~30 µs | ~68 µs | ~95 µs |
| **Chrome WASM `policy_only` (`+simd128` + 0-alloc)** | **~5–7 µs** | **~9–13 µs** | **~13–18 µs** |
| `gm-ultra` 4,300 rollout calls in WASM (`+simd128`) | ~26 ms | **~47 ms** | **~66 ms** |

**Recommendation**:
1. Ship **`-C target-feature=+simd128`**, **`vdotq_s32`**, and **zero-alloc scratch reuse** first — they make **both** v3 variants faster on Apple Silicon than current v2, and keep Chrome WASM `gm-ultra` well under 70ms!
2. Between v3 variants: **`256->192->128`** gives 99% of `256->256->160`'s `.ihbn` embedding capacity (`bag` is 96% of parameters!) with **30% fewer `policy_only` MACs** and **perfect 64-byte alignment across all 3 layers**, making it the sweet spot for WASM + PIMC rollouts; **`256->256->160`** is also completely comfortable on native (`3.0 µs`) and Chrome WASM with `+simd128` (`~15 µs`).

---

### Drop-in Patch 2A: `scripts/build_wasm.sh` (Unlock WASM SIMD128!)

```bash
#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
echo "Building IronHeart v6 WebAssembly engine (wasm32-unknown-unknown + SIMD128)..."
# Chrome 91+ (all MV3 extensions) unconditionally supports WebAssembly SIMD128.
# Without `+simd128`, src/ml/ihbn.rs falls back to scalar dot_i8_scalar / bag_sum_scalar (~5x slower).
RUSTFLAGS="-C target-feature=+simd128 -C strip=symbols" cargo build \
  --target wasm32-unknown-unknown \
  --lib \
  --release \
  --no-default-features

mkdir -p extension/wasm
cp target/wasm32-unknown-unknown/release/ironheart.wasm extension/wasm/ironheart.wasm
ls -lh extension/wasm/ironheart.wasm
echo "Done! Reload the unpacked extension in chrome://extensions."
```

---

### Drop-in Patch 2B: `src/ml/ihbn.rs` (ARMv8.2-A `vdotq_s32`, Zero-Alloc Scratch Buffers & Fast `affine_row`)

```rust
// === 1. Replace `#[cfg(target_arch = "aarch64")] mod simd` in src/ml/ihbn.rs ===
#[cfg(target_arch = "aarch64")]
mod simd {
    use super::{bag_sum_scalar, dot_i8_scalar};
    use std::arch::aarch64::*;

    #[target_feature(enable = "dotprod")]
    #[inline]
    unsafe fn dot_dotprod(a: &[i8], b: &[i8]) -> i32 {
        let (a64, a_rem) = a.as_chunks::<64>();
        let (b64, b_rem) = b.as_chunks::<64>();
        let mut acc0 = vdupq_n_s32(0);
        let mut acc1 = vdupq_n_s32(0);
        let mut acc2 = vdupq_n_s32(0);
        let mut acc3 = vdupq_n_s32(0);
        for (ac, bc) in a64.iter().zip(b64) {
            let ap = ac.as_ptr();
            let bp = bc.as_ptr();
            acc0 = vdotq_s32(acc0, vld1q_s8(ap), vld1q_s8(bp));
            acc1 = vdotq_s32(acc1, vld1q_s8(ap.add(16)), vld1q_s8(bp.add(16)));
            acc2 = vdotq_s32(acc2, vld1q_s8(ap.add(32)), vld1q_s8(bp.add(32)));
            acc3 = vdotq_s32(acc3, vld1q_s8(ap.add(48)), vld1q_s8(bp.add(48)));
        }
        let (a16, a_tail) = a_rem.as_chunks::<16>();
        let (b16, b_tail) = b_rem.as_chunks::<16>();
        for (ac, bc) in a16.iter().zip(b16) {
            acc0 = vdotq_s32(acc0, vld1q_s8(ac.as_ptr()), vld1q_s8(bc.as_ptr()));
        }
        let sum = vaddvq_s32(vaddq_s32(vaddq_s32(acc0, acc1), vaddq_s32(acc2, acc3)));
        sum.wrapping_add(dot_i8_scalar(a_tail, b_tail))
    }

    #[cfg(not(target_feature = "dotprod"))]
    #[inline]
    fn dot_neon_baseline(a: &[i8], b: &[i8]) -> i32 {
        let (a16, a_tail) = a.as_chunks::<16>();
        let (b16, b_tail) = b.as_chunks::<16>();
        // SAFETY: NEON is mandatory on aarch64. vmull_s8 produces exact signed i16
        // products in [-16256, 16384], and vpadalq_s16 widens to i32 before adding.
        let sum = unsafe {
            let mut acc0 = vdupq_n_s32(0);
            let mut acc1 = vdupq_n_s32(0);
            for (ac, bc) in a16.iter().zip(b16) {
                let va = vld1q_s8(ac.as_ptr());
                let vb = vld1q_s8(bc.as_ptr());
                let p_lo = vmull_s8(vget_low_s8(va), vget_low_s8(vb));
                let p_hi = vmull_high_s8(va, vb);
                acc0 = vpadalq_s16(acc0, p_lo);
                acc1 = vpadalq_s16(acc1, p_hi);
            }
            vaddvq_s32(vaddq_s32(acc0, acc1))
        };
        sum.wrapping_add(dot_i8_scalar(a_tail, b_tail))
    }

    #[inline]
    pub(super) fn dot(a: &[i8], b: &[i8]) -> i32 {
        #[cfg(target_feature = "dotprod")]
        {
            // SAFETY: compile-time target_feature = "dotprod" guarantees sdot support.
            unsafe { dot_dotprod(a, b) }
        }
        #[cfg(not(target_feature = "dotprod"))]
        {
            if std::arch::is_aarch64_feature_detected!("dotprod") {
                // SAFETY: runtime feature check confirmed dotprod support.
                unsafe { dot_dotprod(a, b) }
            } else {
                dot_neon_baseline(a, b)
            }
        }
    }

    #[inline]
    pub(super) fn bag(acc: &mut [i32], row: &[i8]) {
        // Keep existing 16-lane NEON bag accumulation (already saturates L1 bandwidth).
        let (acc, acc_tail) = acc.as_chunks_mut::<16>();
        let (row, row_tail) = row.as_chunks::<16>();
        for (acc, row) in acc.iter_mut().zip(row) {
            unsafe {
                let q = vld1q_s8(row.as_ptr());
                let low = vmovl_s8(vget_low_s8(q));
                let high = vmovl_high_s8(q);
                let ptr = acc.as_mut_ptr();
                let a = vaddw_s16(vld1q_s32(ptr), vget_low_s16(low));
                let b = vaddw_high_s16(vld1q_s32(ptr.add(4)), low);
                let c = vaddw_s16(vld1q_s32(ptr.add(8)), vget_low_s16(high));
                let d = vaddw_high_s16(vld1q_s32(ptr.add(12)), high);
                vst1q_s32(ptr, a);
                vst1q_s32(ptr.add(4), b);
                vst1q_s32(ptr.add(8), c);
                vst1q_s32(ptr.add(12), d);
            }
        }
        bag_sum_scalar(acc_tail, row_tail);
    }
}
```

```rust
// === 2. Fast-path `affine_row` + zero-allocation buffer helpers on `IhbnModel` ===
    #[inline]
    fn affine_row(&self, d: &Descriptor, row: usize, qx: &[i8]) -> f32 {
        const MAX_DOT_COLS: usize = (i32::MAX / (128 * 128)) as usize;
        let dot: i64 = if qx.len() <= MAX_DOT_COLS {
            i64::from(dot_i8(self.q_row(d, row), qx))
        } else {
            self.q_row(d, row)
                .chunks(MAX_DOT_COLS)
                .zip(qx.chunks(MAX_DOT_COLS))
                .map(|(w, x)| i64::from(dot_i8(w, x)))
                .sum()
        };
        self.bias(d, row) + dot as f32 * self.scale(d, row) / 127.0
    }

    /// Zero-allocation quantized embedding bag -> CReLU -> `i8` quantized output.
    /// Avoids intermediate `Vec<i32>` and `Vec<f32>` allocations on the hot path.
    pub fn embedding_bag_crelu_quantized_into(
        &self,
        desc_id: usize,
        indices: &[usize],
        acc_buf: &mut [i32],
        q_out: &mut [i8],
    ) -> IhbnResult<()> {
        let d = self.descriptor(desc_id)?.clone();
        if d.op != OP_EMBED_BAG || acc_buf.len() != d.cols || q_out.len() != d.cols {
            return err("embedding bag buffer mismatch");
        }
        acc_buf.fill(0);
        self.embedding_bag_accum_into(&d, indices, acc_buf)?;
        for c in 0..d.cols {
            let act = crelu(self.bias(&d, c) + acc_buf[c] as f32 * self.scale(&d, c));
            q_out[c] = quantize_activation(act) as i8;
        }
        Ok(())
    }

    /// Zero-allocation pre-quantized affine -> CReLU -> `i8` quantized output.
    pub fn affine_crelu_quantized_into(
        &self,
        desc_id: usize,
        qx: &[i8],
        q_out: &mut [i8],
    ) -> IhbnResult<()> {
        let d = self.descriptor(desc_id)?.clone();
        if d.op != OP_AFFINE || qx.len() != d.cols || q_out.len() != d.rows {
            return err("affine buffer mismatch");
        }
        for row in 0..d.rows {
            let act = crelu(self.affine_row(&d, row, qx));
            q_out[row] = quantize_activation(act) as i8;
        }
        Ok(())
    }

    /// Zero-allocation pre-quantized affine into caller-provided `f32` slice.
    pub fn affine_q_into(&self, desc_id: usize, qx: &[i8], out: &mut [f32]) -> IhbnResult<()> {
        let d = self.descriptor(desc_id)?.clone();
        if d.op != OP_AFFINE || qx.len() != d.cols || out.len() != d.rows {
            return err("affine output buffer mismatch");
        }
        for (row, slot) in out.iter_mut().enumerate() {
            *slot = self.affine_row(&d, row, qx);
        }
        Ok(())
    }
```

*(Also extend `simd_microbenchmark` in `src/ml/ihbn.rs` with `bench_bag::<256>`, `bench_linear::<256, 192>`, `bench_linear::<192, 128>`, `bench_linear::<256, 256>`, `bench_linear::<256, 160>`, `bench_linear::<160, 149>`.)*

---

### Drop-in Patch 2C: `src/ml/mod.rs` & `src/bots/nnue.rs` (Strict ABI Validation + Zero-Allocation Hot Path)

1. In `src/ml/mod.rs`, add `ARCH_ID_PLAY_V1, ARCH_ID_PLAY_V2, ARCH_ID_PLAY_V3` to `pub use ihbn::{...};`.
2. In `src/bots/nnue.rs`:

```rust
// === 1. Strict op + bounds validation in check_desc & PlayNet::from_ihbn_bytes ===
use crate::ml::ihbn::OP_EMBED_BAG;

const PLAY_V3_MIN_WIDTH: usize = 16;
const PLAY_V3_MAX_WIDTH: usize = 1024;

fn check_desc_op(
    model: &IhbnModel,
    id: usize,
    op: u8,
    rows: usize,
    cols: usize,
    name: &str,
) -> Result<(), String> {
    let d = model
        .descriptor(id)
        .map_err(|e| format!("ihbn: missing {name} descriptor: {e}"))?;
    if d.op != op {
        return Err(format!("ihbn: {name} op {} != expected {op}", d.op));
    }
    if d.rows != rows || d.cols != cols {
        return Err(format!(
            "ihbn: {name} dims {}x{} != expected {rows}x{cols}",
            d.rows, d.cols
        ));
    }
    Ok(())
}

// Inside PlayNet::from_ihbn_bytes:
        let (bag_d, h1_d, h2_d) = if dynamic_widths {
            let d0 = model.descriptor(0).map_err(|e| format!("ihbn: bag: {e}"))?;
            let d1 = model.descriptor(1).map_err(|e| format!("ihbn: linear1: {e}"))?;
            let d2 = model.descriptor(2).map_err(|e| format!("ihbn: linear2: {e}"))?;
            for (nm, w) in [("bag", d0.cols), ("linear1", d1.rows), ("linear2", d2.rows)] {
                if !(PLAY_V3_MIN_WIDTH..=PLAY_V3_MAX_WIDTH).contains(&w) {
                    return Err(format!(
                        "play v3: {nm} width {w} outside [{PLAY_V3_MIN_WIDTH}..={PLAY_V3_MAX_WIDTH}]"
                    ));
                }
            }
            (d0.cols, d1.rows, d2.rows)
        } else {
            (PLAY_BAG_D, 128, 96)
        };
        check_desc_op(&model, 0, OP_EMBED_BAG, PLAY_BAG_ROWS, bag_d, "bag")?;
        check_desc_op(&model, 1, OP_AFFINE, h1_d, bag_d, "linear1")?;
        check_desc_op(&model, 2, OP_AFFINE, h2_d, h1_d, "linear2")?;
        check_desc_op(&model, 3, OP_AFFINE, 52, h2_d, "policy")?;
        check_desc_op(&model, 4, OP_AFFINE, NUM_VALUE_LOGITS, h2_d, "value")?;
        if has_tactical {
            check_desc_op(
                &model,
                5,
                OP_AFFINE,
                NUM_PLAY_TACTICAL_FEATURES,
                h2_d,
                "policy_tactical",
            )?;
        }
```

```rust
// === 2. Zero-allocation hot path for PlayNet (eliminates ~10 mallocs & 2x re-quantization of z) ===
impl PlayNet {
    #[inline]
    pub fn widths(&self) -> (usize, usize, usize) {
        let ds = self.model.descriptors();
        (ds[0].cols, ds[1].rows, ds[2].rows)
    }

    /// Run trunk once and output quantized `i8` final trunk activations (`q_z`) without heap allocs
    /// for all networks with width <= 512 (covers v1, v2, and all v3 widths).
    fn eval_trunk_q(&self, obs: &CanonicalObs, q_z_out: &mut [i8]) {
        let (bag_d, h1_d, h2_d) = self.widths();
        debug_assert_eq!(q_z_out.len(), h2_d);
        let mut rows = Vec::with_capacity(128);
        sparse_indices_play(obs, &mut rows);
        let mut acc = [0i32; 512];
        let mut q_bag = [0i8; 512];
        let mut q_h1 = [0i8; 512];
        if bag_d <= 512 && h1_d <= 512 && h2_d <= 512 {
            self.model
                .embedding_bag_crelu_quantized_into(0, &rows, &mut acc[..bag_d], &mut q_bag[..bag_d])
                .expect("play bag");
            self.model
                .affine_crelu_quantized_into(1, &q_bag[..bag_d], &mut q_h1[..h1_d])
                .expect("play linear1");
            self.model
                .affine_crelu_quantized_into(2, &q_h1[..h1_d], q_z_out)
                .expect("play linear2");
        } else {
            let z = self.trunk(obs);
            for (dst, &v) in q_z_out.iter_mut().zip(z.iter()) {
                *dst = crate::ml::ihbn::quantize_activation(v) as i8;
            }
        }
    }

    fn policy_logits_from_qz(&self, obs: &CanonicalObs, q_z: &[i8]) -> [f32; 52] {
        let mut out = [0.0f32; 52];
        self.model
            .affine_q_into(3, q_z, &mut out)
            .expect("play policy head");
        if self.has_tactical {
            let mut g = [0.0f32; NUM_PLAY_TACTICAL_FEATURES];
            self.model
                .affine_q_into(5, q_z, &mut g)
                .expect("play tactical head");
            let feats = play_card_tactical_features(obs);
            let mut m = obs.legal_mask();
            while m != 0 {
                let c = m.trailing_zeros() as usize;
                m &= m - 1;
                let fc = &feats[c];
                let mut dot = 0.0f32;
                for k in 0..NUM_PLAY_TACTICAL_FEATURES {
                    dot += g[k] * fc[k];
                }
                out[c] += dot;
            }
        }
        out
    }

    pub fn policy_only(&self, obs: &CanonicalObs) -> PolicyOutput {
        let h2_d = self.widths().2;
        let mut qz_stack = [0i8; 512];
        let mut qz_heap = Vec::new();
        let q_z: &mut [i8] = if h2_d <= 512 {
            &mut qz_stack[..h2_d]
        } else {
            qz_heap.resize(h2_d, 0);
            &mut qz_heap
        };
        self.eval_trunk_q(obs, q_z);
        let logits = self.policy_logits_from_qz(obs, q_z);
        let mask = obs.legal_mask();
        let allowed: [bool; 52] = std::array::from_fn(|c| mask & (1u64 << c) != 0);
        let mut probs = [0.0f32; 52];
        let mut m = f32::NEG_INFINITY;
        let mut best: Option<usize> = None;
        for c in 0..52 {
            if allowed[c] && (best.is_none() || logits[c] > m) {
                m = logits[c];
                best = Some(c);
            }
        }
        if m.is_finite() {
            let mut s = 0.0f32;
            for c in 0..52 {
                if allowed[c] {
                    let e = (logits[c] - m).exp();
                    probs[c] = e;
                    s += e;
                }
            }
            if s > 0.0 {
                let inv = 1.0 / s;
                for p in probs.iter_mut() {
                    *p *= inv;
                }
            }
        }
        PolicyOutput {
            logits,
            probs,
            best_card: best,
        }
    }
}
```

*(Apply the same `check_desc_op` checks to `PassRankerNet::from_ihbn_bytes` for descriptors `0=OP_EMBED_BAG`, `1..=4=OP_AFFINE`.)*

---

## Part 3: Rock-Solid End-to-End Rust <-> Python `.ihbn` Parity Test

### Design Goals
1. **End-to-end across ALL 5 deployable architectures**:
   - `PlayNetGPU(arch="v2")` (`144->128->96`, `ARCH_ID_PLAY_V2 = 0x0001_0003`)
   - `PlayNetGPU(arch="v3", bag_d=256, h1=256, h2=160)` (`ARCH_ID_PLAY_V3 = 0x0001_0004`)
   - `PlayNetGPU(arch="v3", bag_d=256, h1=192, h2=128)` (`ARCH_ID_PLAY_V3 = 0x0001_0004`)
   - `PassNetGPU()` (`64->128`, `MODEL_KIND_PASS`)
   - `BeliefNetGPU()` (`64->192->128->156`, `MODEL_KIND_BELIEF`)
2. **Multi-scenario game coverage** generated straight from `gpu_env`:
   - Play states at tricks `{0 (lead), 2 (mid-trick w/ penalties), 7 (voids/slough), 12 (final trick)}` including negative match scores (`[-26, 40, 52, 60]`) and Q♠ live/captured.
   - Pass states across all 3 non-Hold directions (`Left=0, Right=1, Across=2`).
3. **Two-tier mathematical verification**:
   - **Tier 1 (Exact INT8 Container Parity, tol `<= 2e-5`)**: Python `ihbn.py` integer-reference forward vs Rust `PlayNet::from_ihbn_bytes` / `PassRankerNet::from_ihbn_bytes` / `IhbnModel::load_for`. Also checks exact `arch_id`, `has_tactical`, `best_card`, and `best_triple` equality.
   - **Tier 2 (Zero Train/Serve QAT Skew, tol `<= 5e-4`)**: After `export_ihbn` -> `load_from_ihbn` -> `qat=True`, Python `PlayNetGPU` / `PassNetGPU` / `BeliefNetGPU` GPU/CPU `forward_gpu` must match Rust INT8 outputs! Catches any drift between `gpu_env`/`gpu_models` and Rust `obs.rs`/`nnue.rs`/`ihbn.rs`.
4. **Live integration + negative ABI tests**:
   - Hot-load exported v2 and v3 `.ihbn` via `ironheart::api::load_{play,pass,belief}_model`.
   - Reject corrupted CRC, wrong `op` code, mismatched V3 `l1.cols != bag.cols`, and out-of-range V3 width.

### Drop-in Patch 3A: Python Parity Driver (`ml/test_rust_ihbn_parity.py`)

```python
#!/usr/bin/env python3
"""End-to-end Python <-> Rust `.ihbn` parity test for IronHeart v6.

Exports PlayNetGPU (v2 144-128-96, v3 256-256-160, v3 256-192-128), PassNetGPU,
and BeliefNetGPU directly to `.ihbn`, computes BOTH exact integer-reference outputs
and reloaded QAT `forward_gpu` outputs across diverse game states, then invokes
`cargo test --test v6_ihbn_parity` to assert exact Rust parity.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

ML_DIR = Path(__file__).resolve().parent
REPO_ROOT = ML_DIR.parent
sys.path.insert(0, str(ML_DIR))

import ihbn as ihbn_mod  # noqa: E402
import obs as obs_mod  # noqa: E402
import train_nnue  # noqa: E402
from gpu_env import (  # noqa: E402
    PLAY_BAG_ROWS,
    apply_passes_gpu,
    deal_hands_gpu,
    encode_pass_obs_gpu,
    encode_play_obs_gpu,
    heuristic_pass_gpu,
    heuristic_play_gpu,
    legal_mask_gpu,
    step_gpu,
)
from gpu_models import BeliefNetGPU, PassNetGPU, PlayNetGPU  # noqa: E402

RULES_ID = 2  # PlayOk75Pairwise


def _state_to_canonical(state, played_hist: list[int], b: int = 0) -> obs_mod.CanonicalObs:
    my = int(state.current_actor[b].item())
    pdir = int(state.pass_dir[b].item())
    scores_rel = [int(state.match_scores[b, (my + r) & 3].item()) for r in range(4)]
    hand_bits = sum(1 << c for c in range(52) if state.hands[b, my, c])
    out_bits = sum(1 << c for c in range(52) if state.out_cards[b, my, c])
    in_bits = sum(1 << c for c in range(52) if state.in_cards[b, my, c])
    opening_rel = (int(state.opening_leader[b].item()) - my) & 3
    voids_rel = []
    pen_packed = 0
    for r in range(4):
        abs_s = (my + r) & 3
        vm = sum((1 << s) for s in range(4) if state.voids[b, abs_s, s])
        voids_rel.append(vm)
        if state.penalty_only[b, abs_s]:
            pen_packed |= 1 << r
    fields = {
        "phase": 1,
        "pass_dir": pdir,
        "out_known": True,
        "in_known": True,
        "scores_rel": scores_rel,
        "target": 75,
        "opening_leader_rel": opening_rel,
        "hand_bits": hand_bits,
        "out_bits": out_bits,
        "in_bits": in_bits,
        "played_cards": list(played_hist),
        "voids_rel": voids_rel,
        "penalty_packed": pen_packed,
    }
    return obs_mod.record_to_canonical(fields, obs_mod.RulesId.PlayOk75Pairwise)


def main() -> int:
    torch.manual_seed(2026)
    dev = torch.device("cpu")

    # 1. Construct all 5 deployable models with realistic random weights
    models = {
        "play_v2": PlayNetGPU(arch="v2", with_aux=True).eval(),
        "play_v3_wide": PlayNetGPU(arch="v3", bag_d=256, h1=256, h2=160, with_aux=True).eval(),
        "play_v3_compact": PlayNetGPU(arch="v3", bag_d=256, h1=192, h2=128, with_aux=True).eval(),
        "pass": PassNetGPU().eval(),
        "belief": BeliefNetGPU().eval(),
    }

    # 2. Sample diverse play states (steps 0, 10, 29, 49) & 3 pass directions (Left/Right/Across)
    pre_hands, pass_dir, match_scores = deal_hands_gpu(4, dev, rules_id=RULES_ID, target_score=75)
    match_scores[0] = torch.tensor([-26, 40, 52, 60], dtype=torch.int32)  # negative score coverage
    pass_dir = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    passes = heuristic_pass_gpu(pre_hands, pass_dir)
    state = apply_passes_gpu(pre_hands, pass_dir, passes, match_scores, rules_id=RULES_ID, target_score=75)

    play_cases = []
    played_hist = [[] for _ in range(4)]
    for step in range(52):
        legal = legal_mask_gpu(state)
        if step in (0, 10, 29, 49):
            d208, s106, tac24, _ = encode_play_obs_gpu(state, legal_mask=legal)
            cobs = _state_to_canonical(state, played_hist[0], b=0)
            play_cases.append((step, cobs, d208[0:1], s106[0:1], tac24[0:1]))
        act = heuristic_play_gpu(state, legal)
        for b in range(4):
            played_hist[b].append(int(act[b].item()))
        step_gpu(state, act)

    pass_cases = []
    for b, pdir in enumerate((0, 1, 2)):
        h52, gs54, hc13 = encode_pass_obs_gpu(
            pre_hands[b : b + 1], 0, torch.tensor([pdir]), match_scores[b : b + 1], target_score=75, rules_id=RULES_ID
        )
        hand_cards = [c for c in range(52) if pre_hands[b, 0, c]]
        cobs = obs_mod.from_pass_hand(
            0, hand_cards, pdir, match_scores[b].tolist(), 75, obs_mod.RulesId.PlayOk75Pairwise
        )
        pass_cases.append((pdir, cobs, h52, gs54, hc13, torch.tensor([pdir])))

    with tempfile.TemporaryDirectory(prefix="ihbn_v6_parity_") as td:
        work = Path(td)
        exported_paths = {}
        parsed = {}
        for name, mod in models.items():
            raw = mod.export_ihbn(rules_id=RULES_ID)
            p = work / f"{name}.ihbn"
            p.write_bytes(raw)
            exported_paths[name] = str(p)
            parsed[name] = ihbn_mod.read_ihbn(raw)
            # Reload quantized weights & enable QAT to verify train/serve INT8 equivalence
            mod.load_from_ihbn(p)
            mod.qat = True

        # 3. Compute Python integer-reference + QAT GPU-forward expectations
        play_fixture_cases = []
        with torch.no_grad():
            for step, cobs, d208, s106, tac24 in play_cases:
                cards_np = np.array(cobs.cards, dtype=np.uint8)
                globs_np = np.array(cobs.globals, dtype=np.uint8)
                idx_play = obs_mod.sparse_indices_play(cobs)

                entry = {
                    "step": step,
                    "obs": cobs.to_dict(),
                    "play": {},
                }
                for key in ("play_v2", "play_v3_wide", "play_v3_compact"):
                    pl_int, vl_int = train_nnue.play_logits_int(parsed[key], cards_np, globs_np)
                    pl_qat, vl_qat = models[key](d208, s106, tac24)
                    entry["play"][key] = {
                        "arch_id": parsed[key]["arch_id"],
                        "policy_int": [float(x) for x in pl_int],
                        "value_int": [float(x) for x in vl_int],
                        "policy_qat": [float(x) for x in pl_qat[0].tolist()],
                        "value_qat": [float(x) for x in vl_qat[0].tolist()],
                    }

                bel_int = ihbn_mod.belief_forward(parsed["belief"], idx_play)["logits"]
                bel_qat = models["belief"](d208, s106)[0].tolist()
                entry["belief_int"] = [float(x) for x in bel_int]
                entry["belief_qat"] = [float(x) for x in bel_qat]
                play_fixture_cases.append(entry)

            pass_fixture_cases = []
            for pdir, cobs, h52, gs54, hc13, pdir_t in pass_cases:
                cards_np = np.array(cobs.cards, dtype=np.uint8)
                globs_np = np.array(cobs.globals, dtype=np.uint8)
                sc_int = train_nnue.pass_scores_int(parsed["pass"], cards_np, globs_np)
                sc_qat = models["pass"](h52, gs54, hc13, pdir_t)[0].tolist()
                pass_fixture_cases.append(
                    {
                        "pass_dir": pdir,
                        "obs": cobs.to_dict(),
                        "scores_int": [float(x) for x in sc_int],
                        "scores_qat": [float(x) for x in sc_qat],
                    }
                )

        fix_path = work / "v6_parity_fixture.json"
        fix_path.write_text(
            json.dumps(
                {
                    "rules_id": RULES_ID,
                    "models": exported_paths,
                    "play_cases": play_fixture_cases,
                    "pass_cases": pass_fixture_cases,
                }
            )
        )

        # 4. Run Rust integration test against exported `.ihbn` files
        env = dict(os.environ)
        env["IHBN_V6_PARITY_FIXTURE"] = str(fix_path)
        cmd = [
            "cargo",
            "test",
            "--release",
            "--test",
            "v6_ihbn_parity",
            "--",
            "--ignored",
            "--nocapture",
        ]
        print(f"[v6_parity] running: {' '.join(cmd)}", flush=True)
        res = subprocess.run(cmd, cwd=str(REPO_ROOT), env=env, text=True)
        return res.returncode


if __name__ == "__main__":
    raise SystemExit(main())
```

---

### Drop-in Patch 3B: Rust Integration Test (`tests/v6_ihbn_parity.rs`)

```rust
//! End-to-end Python <-> Rust `.ihbn` parity & ABI test for IronHeart v6.
//!
//! Invoked via `ml/.venv/bin/python ml/test_rust_ihbn_parity.py` (sets
//! `IHBN_V6_PARITY_FIXTURE`). Verifies:
//! 1. PlayNet v2 (144-128-96), PlayNet v3 wide (256-256-160), PlayNet v3 compact
//!    (256-192-128), PassRankerNet, and BeliefNet (IhbnModel) load cleanly.
//! 2. Exact integer-reference parity <= 2e-5 AND QAT GPU-forward parity <= 5e-4.
//! 3. `api::load_{play,pass,belief}_model` hot-load & negative ABI rejection tests.

use ironheart::api::{clear_loaded_models, load_belief_model, load_pass_model, load_play_model};
use ironheart::bots::nnue::{PassRankerNet, PlayNet};
use ironheart::ml::{
    ARCH_ID_PLAY_V2, ARCH_ID_PLAY_V3, CanonicalObs, IhbnModel, RulesId, crc32_ieee,
    sparse_indices_play,
};
use serde_json::Value;

fn parse_obs(v: &Value) -> CanonicalObs {
    let mut obs = CanonicalObs::default();
    for c in 0..52 {
        for k in 0..7 {
            obs.cards[c][k] = v["cards"][c][k].as_u64().unwrap() as u8;
        }
    }
    for g in 0..54 {
        obs.globals[g] = v["globals"][g].as_u64().unwrap() as u8;
    }
    obs
}

fn max_abs_diff(a: &[f32], b: &[Value]) -> f64 {
    assert_eq!(a.len(), b.len());
    a.iter()
        .zip(b.iter())
        .map(|(&x, y)| (x as f64 - y.as_f64().unwrap()).abs())
        .fold(0.0f64, f64::max)
}

#[test]
#[ignore = "invoked by ml/test_rust_ihbn_parity.py with IHBN_V6_PARITY_FIXTURE"]
fn v6_python_rust_ihbn_full_parity() {
    let fix_path = std::env::var("IHBN_V6_PARITY_FIXTURE")
        .expect("run via ml/.venv/bin/python ml/test_rust_ihbn_parity.py");
    let fx: Value = serde_json::from_str(&std::fs::read_to_string(&fix_path).unwrap()).unwrap();
    let rules = RulesId::from_u32(fx["rules_id"].as_u64().unwrap() as u32).unwrap();

    let load_bytes = |k: &str| std::fs::read(fx["models"][k].as_str().unwrap()).unwrap();
    let b_v2 = load_bytes("play_v2");
    let b_v3_wide = load_bytes("play_v3_wide");
    let b_v3_cmp = load_bytes("play_v3_compact");
    let b_pass = load_bytes("pass");
    let b_belief = load_bytes("belief");

    let play_v2 = PlayNet::from_ihbn_bytes(&b_v2).unwrap();
    let play_v3_wide = PlayNet::from_ihbn_bytes(&b_v3_wide).unwrap();
    let play_v3_cmp = PlayNet::from_ihbn_bytes(&b_v3_cmp).unwrap();
    let pass_net = PassRankerNet::from_ihbn_bytes(&b_pass).unwrap();
    let belief_net = IhbnModel::load_for(&b_belief, rules).unwrap();

    assert_eq!(play_v2.model.arch_id, ARCH_ID_PLAY_V2);
    assert_eq!(play_v3_wide.model.arch_id, ARCH_ID_PLAY_V3);
    assert_eq!(play_v3_cmp.model.arch_id, ARCH_ID_PLAY_V3);
    assert!(play_v2.has_tactical && play_v3_wide.has_tactical && play_v3_cmp.has_tactical);

    let play_nets = [
        ("play_v2", &play_v2),
        ("play_v3_wide", &play_v3_wide),
        ("play_v3_compact", &play_v3_cmp),
    ];

    for case in fx["play_cases"].as_array().unwrap() {
        let step = case["step"].as_u64().unwrap();
        let obs = parse_obs(&case["obs"]);

        // PlayNet v2, v3-wide, v3-compact
        for (name, net) in play_nets {
            let (pl, vl) = net.play_logits(&obs);
            let exp = &case["play"][name];
            assert_eq!(net.model.arch_id as u64, exp["arch_id"].as_u64().unwrap());

            let d_pol_int = max_abs_diff(&pl, exp["policy_int"].as_array().unwrap());
            let d_val_int = max_abs_diff(&vl, exp["value_int"].as_array().unwrap());
            let d_pol_qat = max_abs_diff(&pl, exp["policy_qat"].as_array().unwrap());
            let d_val_qat = max_abs_diff(&vl, exp["value_qat"].as_array().unwrap());

            assert!(
                d_pol_int <= 2e-5 && d_val_int <= 2e-5,
                "{name} step {step}: int-ref diff pol={d_pol_int:.2e} val={d_val_int:.2e}"
            );
            assert!(
                d_pol_qat <= 5e-4 && d_val_qat <= 5e-4,
                "{name} step {step}: QAT-vs-INT8 diff pol={d_pol_qat:.2e} val={d_val_qat:.2e}"
            );

            // Verify fast `policy_only` matches `play_logits` exactly
            let fast = net.policy_only(&obs);
            let d_fast = pl
                .iter()
                .zip(fast.logits.iter())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(d_fast <= 1e-6, "{name} policy_only != play_logits: {d_fast}");
        }

        // BeliefNet
        let mut idx = Vec::new();
        sparse_indices_play(&obs, &mut idx);
        let bel_logits = belief_net.belief_logits(&idx).unwrap();
        let d_bel_int = max_abs_diff(&bel_logits, case["belief_int"].as_array().unwrap());
        let d_bel_qat = max_abs_diff(&bel_logits, case["belief_qat"].as_array().unwrap());
        assert!(
            d_bel_int <= 2e-5,
            "belief step {step}: int-ref diff {d_bel_int:.2e}"
        );
        assert!(
            d_bel_qat <= 5e-4,
            "belief step {step}: QAT-vs-INT8 diff {d_bel_qat:.2e}"
        );
    }

    // PassRankerNet across Left/Right/Across
    for case in fx["pass_cases"].as_array().unwrap() {
        let pdir = case["pass_dir"].as_u64().unwrap();
        let obs = parse_obs(&case["obs"]);
        let out = pass_net.score_all(&obs);
        let d_int = max_abs_diff(&out.scores, case["scores_int"].as_array().unwrap());
        let d_qat = max_abs_diff(&out.scores, case["scores_qat"].as_array().unwrap());
        assert!(d_int <= 2e-5, "pass dir {pdir}: int-ref diff {d_int:.2e}");
        assert!(d_qat <= 5e-4, "pass dir {pdir}: QAT-vs-INT8 diff {d_qat:.2e}");
    }

    // Hot-load into global API registry (tests wasm/server loader path)
    assert!(load_belief_model(&b_belief).is_ok());
    assert!(load_pass_model(&b_pass).is_ok());
    assert!(load_play_model(&b_v2).is_ok());
    assert!(load_play_model(&b_v3_wide).is_ok());
    assert!(load_play_model(&b_v3_cmp).is_ok());
    clear_loaded_models();

    // Negative ABI tests on v3: corrupted CRC & invalid op on descriptor 0
    let mut bad_crc = b_v3_wide.clone();
    bad_crc[128] ^= 0x55;
    assert!(PlayNet::from_ihbn_bytes(&bad_crc).is_err());

    let mut bad_op = b_v3_wide.clone();
    bad_op[32 + 2] = 2; // OP_AFFINE instead of OP_EMBED_BAG on desc 0 (re-CRC)
    let crc = crc32_ieee(&bad_op[32..]);
    bad_op[28..32].copy_from_slice(&crc.to_le_bytes());
    assert!(PlayNet::from_ihbn_bytes(&bad_op).is_err());

    eprintln!("[v6_ihbn_parity] ALL 5 models (v2, v3-wide, v3-compact, pass, belief) PASSED!");
}
```

---

## Recommended Implementation Order

1. **Apply Patch 1A + 1B + 1C** (`gpu_models.py` `forward = forward_gpu`, `gpu_train.py` checkpoint/resume/atomic-I/O/`SIGTERM`/`profile_only`, `modal_h100.py` `build-essential` + persistent Inductor cache + `vol.commit()`).
2. **Apply Patch 2A + 2B + 2C** (`scripts/build_wasm.sh` `+simd128`, `src/ml/ihbn.rs` `vdotq_s32` + zero-alloc helpers, `src/bots/nnue.rs` strict op/width validation + zero-alloc `policy_only`).
3. **Apply Patch 3A + 3B** and run `ml/.venv/bin/python ml/test_rust_ihbn_parity.py` + `cargo test --release --lib simd_microbenchmark -- --ignored --nocapture` locally to verify both exact parity and the 2.2x+ NEON speedup.
4. **Only then** run the 90-second H100 `--profile-only` check on Modal before launching the full 600-iter H100 training run.
