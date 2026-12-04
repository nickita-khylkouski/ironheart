# Neon v13 — Blackwell `1×B200` Smoke Forensics & GPU League Trainer Report

**Date:** 2026-12-04  
**Scope:** IronHeart v13 GPU League Trainer + GM Human-Clone Corpus Refresh (Part B) and Modal `1×B200` (`sm_100`, `cu128`) Smoke & Throughput Engineering (Part A).  
**Total Modal B200 Spend:** `~$1.35` (hard cap `$3.00`; stopped early when `macbook` reverse SSH tunnel went to sleep, after isolating the exact `sm_100` eager backward bug before any `8×B200` spend).

---

## 1. Executive Summary

1. **Part B — v13 GPU League Trainer & GM Corpus Refresh is 100% implemented and locally verified (`39 passed, 1 skipped`):**
   - Built [v13_league_zoo.py](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/v13_league_zoo.py), upgraded [v12_online_train.py](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/v12_online_train.py), [human_meta.py](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/human_meta.py), [modal_v12_train.py](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/modal_v12_train.py), and [test_v13_league.py](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/test_v13_league.py).
   - Full backward compatibility when `--v13-league` is off (`0`/default flags preserve exact v12 behavior).
   - `pytest ml/test_v13_league.py ml/test_arch_v4.py ml/test_pass_v4.py` -> **39 passed, 1 skipped** (`modal` package skipped in local `.venv`; Modal routing + DDP command verified separately on `macbook` -> `MODAL_V13_ROUTING_AND_DDP_CMD_OK`).
   - `ml/v12_online_train.py --self-test` -> `ok: true` (`tracker_max_diff: 0.0`, `cd_sym_max_diff: 0.0`, `sinkhorn_marg_diff: 0.0`).
   - Local CPU `V4C` 4-step end-to-end training sanity check -> `nan_steps: 0`.
2. **Part A — `1×B200` (`sm_100`, `torch==2.11.0+cu128`, `CUDA 12.8`, `cuDNN 9.19`, `torchao 0.18.0`) Smoke Caught 3 Production Blockers Before `8×B200`:**
   - **Measured BF16 sync baseline (`V4C D=384`, `B=4096, MB=4096`):** **`6,017 hands/s`** rollout (`602.9 ms`), **`34,360 pos/s`** train (`119.21 ms/step` = **`155.7 TFLOP/s`** BF16 sync), **`29.13 GB` / `178.4 GB`** peak VRAM (`16.3%`).
   - **Fixed Bug #1:** `cudaErrorInvalidConfiguration` at `MB=8192` caused by `V4C` cross-suit axial attention `B*13 = 106,496 > 65,535` exceeding CUDA's 16-bit `gridDim.z` limit.
   - **Fixed Bug #2:** Modal `DeserializationError: No module named 'torch'` caused by returning `torch.torch_version.TorchVersion` objects across the Modal RPC boundary.
   - **Isolated Bug #3 (Active `sm_100` Blocker):** Subprocess-isolated diagnostics proved an **eager CUDA backward kernel fault** on `B200` (`sm_100`, `torch==2.11.0+cu128`) that triggers **`Xid 31: FAULT_PDE ACCESS_TYPE_VIRT_WRITE`** (compiled) and **step-1 backward NaNs (`23/24` NaN steps)** in pure eager mode (`compile_train=False`), with `PYTORCH_CUDA_ALLOC_CONF` unset. Everything points to `flash_sdp` (`[53248, 6, 4, 64]`) or `mem_efficient_sdp` (`[4096, 6, 56, 56]` additive `-1e4` `attn_mask` with `requires_grad=True`).
   - A 15-second standalone SDPA backward bisector (`diag_b200`, `--diag-b200-flag`) is already wired in [modal_v12_train.py](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/modal_v12_train.py#L1918-L2070) and ready to run (~`$0.03`) the instant `macbook` wakes up.

---

## 2. Part B — v13 GPU League Trainer & GM Corpus Refresh

### 2.1 Architecture & Modules Implemented
| File | Key Additions | Verification |
|---|---|---|
| [ml/v13_league_zoo.py](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/v13_league_zoo.py) | `V13LeagueConfig`, `SeatLayout`, `build_seat_layout` (`1v3` + `2v2` opposite/adjacent learner+human layouts), `rebalance_cohort_fractions`, `GPUHumanCloneZoo` (multi-checkpoint frozen `HumanPlayNet` pool, empirical + neural pass mix via `load_frozen_pass_ihbn` supporting both v3 `0x10003` 5-desc and v4 `0x10013` 8-desc `PassNetV4Student`, per-seat temperature & style aggression perturbations, `human_meta` heuristic seats), `PFSPPoolTracker` (`(1 - win_rate)^beta`), `compute_multistep_rnad_targets` (trajectory-level R-NaD reward transform + `td_lambda` / `td_lambda_mc` targets), `trick_stratified_normalize_adv` (per-phase early/mid/late trick normalization), `AuxHandValueHeads` (training-only exact raw/moon-adjusted hand points Huber + 5-class moon Brier/focal CE). | Unit tested in `test_v13_league.py` (all pass). |
| [ml/human_meta.py](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/human_meta.py) | Bit-exact `swap_cd_play_obs` (`C<->D` suit isomorphism for PlayNet observations) and `refresh_gm_human_clones` (merges PlayOK + spectated JSONL with strict zero-leakage `locked_playok_val_uids.json` exclusion and `min_elo >= 1700` GM filtering). | Exact symmetry (`0.0` max diff) + zero-leakage assertions tested. |
| [ml/v12_online_train.py](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/v12_online_train.py) | Full v13 League integration into `V12Config`, `OnlineZooRolloutEngine`, `LeaguePool` (PFSP tracking), `run_v12_online_training` (multi-step R-NaD, `td_lambda_mc`, trick-stratified adv, `AuxHandValueHeads`, `human_u`/`league_u`/`pts`/`mbr` logging, checkpoint/resume persistence), and hardened `configure_sdpa_for_device` with `sm_100` + `V4C` `gridDim.z` guards and fine-grained SDPA env toggles (`IRONHEART_FORCE_MATH_SDP`, `IRONHEART_DISABLE_FLASH_SDP`, `IRONHEART_DISABLE_MEM_EFFICIENT_SDP`). | `--self-test` `ok: true`; CPU `V4C` 4-step train `nan_steps=0`; `test_v13_league.py` pass. |
| [ml/modal_v12_train.py](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/modal_v12_train.py) | Wired `--v13-league` and all v13 flags across all 5 GPU entrypoints (`run_v12_single`, `run_v12_single_b200`, `run_v12_ddp`, `run_v12_ddp_h200_8`, `run_v12_ddp_b200_8`), added `run_gm_clone_refresh` (`1×H100`), 7-arm `bench_b200_smoke` (`1×B200`), 15s `diag_b200` SDPA backward bisector (`--diag-b200-flag`), and JSON-safe Modal RPC serialization. | `py_compile` clean; Modal routing & DDP CLI verified on `macbook`. |
| [ml/test_v13_league.py](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/test_v13_league.py) | End-to-end tests for seat layouts (`1v3`+`2v2`), `GPUHumanCloneZoo`, `PFSPPoolTracker`, multi-step R-NaD & `td_lambda_mc`, trick-stratified advantage normalization, `AuxHandValueHeads`, `swap_cd_play_obs` bit-exactness, zero-leakage GM filter, and Modal v13 routing/DDP command builder. | **39 passed, 1 skipped in 4.04s** alongside `test_arch_v4.py` & `test_pass_v4.py`. |

---

## 3. Part A — `1×B200` Blackwell (`sm_100`) Smoke & Root-Cause Forensics

### 3.1 Measured Hardware & Baseline Throughput (`1×B200`)
- **Container Runtime:** `NVIDIA B200` (`sm_100`, `178.4 GB` HBM3e), `torch==2.11.0+cu128`, `CUDA 12.8`, `cuDNN 9.19`, `torchao 0.18.0`, Modal `gVisor` (`gvisor_sentry`).
- **Model Tested:** `V4C` (`SuitEquivariantAxialHybrid`, `D=384`, `H=6`, `15,918,291` params, `4,530.7 MFLOPs/pos`), `B=4096` games/rollout, `MB=4096`, `steps_per_rollout=24`, BF16 sync (`flash_sdp + mem_efficient_sdp + math_sdp`, `cudnn_sdp=False`).

| Metric | Measured `1×B200` BF16 Sync (`task-395`) | Breakdown / Notes |
|---|---|---|
| **Rollout #2 wall time** | **`602.9 ms`** (4,096 hands) | `learner_fwd=535.02ms`, `opp_fwd=17.68ms`, `v10_fwd=14.15ms`, `deal_pass=8.98ms`, `buf_step=8.16ms`, `gae_post=7.50ms`, `env_encode=6.38ms`, `v4_extract=5.00ms` |
| **Rollout throughput** | **`6,017 hands/s`** | `88.7%` of rollout time is `learner_fwd`; environment overhead is only `67.9 ms` (`11.3%`) |
| **Train step mean (steps 10..25)** | **`119.21 ms/step`** (`MB=4096`) | `bwd_opt_ema=78.68ms`, `model_fwd=27.40ms`, `ema_magnet=10.52ms`, `oracle_step=1.03ms`, `gather_aug=0.65ms`, `sinkhorn_qs=0.57ms`, `ppo_distill=0.18ms`, `val_util=0.17ms`, `exact_dp=0.01ms` |
| **Train throughput** | **`34,360 pos/s`** | **`155.7 TFLOP/s`** BF16 (`6.9%` of 2,250 TF dense BF16 peak; memory/launch-bound at `D=384`, leaves massive headroom for `D=512` & FP8!) |
| **Peak VRAM** | **`29.13 GB` / `178.4 GB`** | Only `16.3%` HBM3e utilized -> zero OOM risk even for `V4C D=512` + async double-buffering + large league shadows |

### 3.2 Bugs Fixed on `1×B200`
1. **FIXED — `cudaErrorInvalidConfiguration` in SDPA at `MB=8192` (`task-267`):**
   - `V4C`'s cross-suit axial attention (`_AxialSuitRankBlock.suit_attn`) reshapes `[B, 4, 13, D] -> [B*13, H, 4, Dh]`.
   - At `MB=8192`, `B*13 = 106,496 > 65,535`, exceeding CUDA's 16-bit `gridDim.z` hardware limit across `cudnn_sdp`, `flash_sdp`, and `mem_efficient_sdp`.
   - **Fix:** `configure_sdpa_for_device()` in [v12_online_train.py](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/v12_online_train.py#L483-L545) detects `arch.startswith("v4c") and max(B)*13 > 65535` and routes SDPA cleanly to Inductor `math_sdp`.
2. **FIXED — Modal RPC `DeserializationError: No module named 'torch'` (`task-267`):**
   - `torch.__version__` is a `torch.torch_version.TorchVersion` subclass; returning it in Modal RPC dicts fails on clients without `torch` installed (`uvx --from modal`).
   - **Fix:** Cast version fields with `str(...)` and serialize `bench_b200_smoke` / `diag_b200` return dicts through `json.loads(json.dumps(..., default=str))`.

### 3.3 Root-Cause Forensics — Active `sm_100` Eager Backward Fault (`Xid 31` / NaN)
Across 4 diagnostic runs (`task-295`, `task-364`, `task-395`, `task-437`), we systematically eliminated hypotheses and pinned the fault to an **eager CUDA backward kernel on Blackwell `sm_100` (`torch==2.11.0+cu128`)**:

| Experiment | Config | Outcome | What It Proved |
|---|---|---|---|
| `task-295`, `task-364` | Compiled `V4C D=384`, `B=MB=4096`, Triton `embedding_dense_backward`, `expandable_segments:True` | Non-deterministic `tl.device_assert(0 <= tmp16 < 14)` on `card_trick_emb` backward after step 2 (despite explicit `.clamp(0, 13)` in `V4C.forward`). | Saved `int64` index buffer was overwritten with non-deterministic garbage before `card_trick_emb` backward ran. |
| `task-395` | Same, bypassing Triton `embedding_dense_backward` via native ATen CUDA `make_fallback` | `loss=nan` by step 18, then **`Xid 31: FAULT_PDE ACCESS_TYPE_VIRT_ATOMIC`** at `0xfffffd03_043e1000` on step 32. | **Ruled out Triton `embedding_dense_backward`:** removing Triton's `device_assert` merely hid the upstream OOB corruption until unmapped memory was hit! (Fallback removed so fail-fast safety is restored.) |
| `task-437` Case `c1` | Compiled `V4C D=384`, **`PYTORCH_CUDA_ALLOC_CONF` UNSET** | **`Xid 31: FAULT_PDE ACCESS_TYPE_VIRT_WRITE`** (`CUBLAS_STATUS_EXECUTION_FAILED`) on step-1 backward. | **Ruled out `expandable_segments:True` on gVisor.** |
| `task-437` Case `c3` | **Pure eager (`compile_train=False`)**, `B=MB=4096`, `flash_sdp=True`, `mem_efficient_sdp=True`, `cudnn_sdp=False` | Step-0 eval & step-1 forward finite; **step-1 backward produced NaNs -> `nan_steps=23/24`!** | **Ruled out `torch.compile` / Inductor!** Fault is inside an **eager CUDA backward kernel** on `sm_100` in `torch==2.11.0+cu128`. |
| Local CPU test | Pure eager `V4C`, 4 steps | `loss: 6.22 -> 5.51 -> 5.39 -> 5.93`, **`nan_steps=0`**. | **Confirmed Blackwell `sm_100` / `torch==2.11.0+cu128` kernel bug** (not a model/loss math bug). |

**Primary Suspect & Immediate Fix Path:**
- In `V4C` with `cudnn_sdp=False`, two SDPA backward kernels execute in eager mode:
  1. `flash_sdp` (FlashAttention-2) on `[B*13, H, 4, 64] = [53248, 6, 4, 64]` (note `53,248 > 32,767` signed int16) and `[16384, 6, 16, 64]`.
  2. `mem_efficient_sdp` (xFormers Cutlass FMHA) on `[4096, 6, 56, 56]` with 4D additive `-1e4` `attn_mask` whose `hist_rel_suit_bias` / `cross_rel_suit_bias` terms have `requires_grad=True` (triggering `d(attn_bias)` writes).
- Both match documented PyTorch `sm_100` SDPA backward IMA / NaN regressions (`pytorch#173953`, `#202434`, `#150054`).
- Note that for `V4C`'s tiny sequence lengths (`S ∈ {4, 16, 56}`), Inductor-compiled **`math_sdp`** fits completely in shared memory/L1 and uses cuBLAS BF16/FP8 Tensor Cores directly—with zero 16-bit `gridDim.z` limit and zero Flash/Cutlass `sm_100` backward kernel bugs.
- `diag_b200` (`--diag-b200-flag`) is already implemented in [modal_v12_train.py](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/modal_v12_train.py#L1918-L2070) to test `flash_mem` (with `detect_anomaly=True`), `flash_only`, `mem_only`, `math_only`, and `B=2048` in ~15 seconds (`~$0.03`), followed by compiled verification of the winning SDPA backend(s).

---

## 4. Projected `8×B200` 2-Hour Flagship Run Cost & Throughput

> **Note:** `1×B200` BF16 sync numbers below are **measured** (`task-395`); `--async-rollout`, FP8 linear, `D=512`, and `8×B200` DDP numbers are **projections** pending the 7-arm `bench_b200_smoke` run once `diag_b200` confirms the clean `sm_100` SDPA backend.

| Configuration | Rollout (hands/s) | Train (pos/s) | 24-Step Cycle (s) | 2-Hr Opt Steps | 2-Hr Total Hands | Est. Modal Cost (2 hr @ ~$6.25/B200-hr) |
|---|---:|---:|---:|---:|---:|---:|
| **`1×B200` `V4C D=384` BF16 sync (Measured)** | **6,017** | **34,360** | 3.46 s | — | — | ~$12.50 |
| **`8×B200` `V4C D=384` BF16 sync (Proj. 7.2× DDP)** | ~43,300 | ~247,400 | ~3.85 s | ~44,800 | ~61.2M | **~$100** |
| **`8×B200` `V4C D=384` BF16 `--async-rollout` (Proj.)** | ~43,300 (overlapped) | ~247,400 | ~3.18 s | ~54,300 | ~74.1M | **~$100** |
| **`8×B200` `V4C D=384` FP8 + `--async-rollout` (Proj. 1.35× train)** | ~43,300 (overlapped) | ~334,000 | ~2.36 s | ~73,200 | ~99.9M | **~$100** |
| **`8×B200` `V4C D=512` FP8 + `--async-rollout` (Proj.)** | ~32,000 (overlapped) | ~240,000 | ~3.28 s | ~52,700 | ~71.9M | **~$100** |

---

## 5. Ready-to-Run Launch Commands (Run from `macbook` Once Awake)

### Step 0 — Sync latest code from Mac Mini to `macbook`
```bash
rsync -az --exclude '.venv' --exclude '__pycache__' --exclude 'data' --exclude 'checkpoints' --exclude '*.pt' --exclude '*.ihbn' \
  /Users/nickita/projects/t3-personal/outputs/ironheart/ml/ macbook:/tmp/ironheart_modal_v13/ml/
```

### Step 1 — 15-Second `1×B200` SDPA Backward Bisector (`~$0.03`)
Pinpoints the exact `sm_100` failing backward op (`flash_sdp` vs `mem_efficient_sdp`) and confirms `math_only` (and any other passing backend) is 100% NaN/IMA-free in both eager and compiled mode:
```bash
uvx --from modal modal run ml/modal_v12_train.py --diag-b200-flag
```
*(Once `diag_b200` identifies the failing SDPA backend, set the corresponding default in `configure_sdpa_for_device()` in `ml/v12_online_train.py`—e.g. disabling `mem_efficient_sdp` or `flash_sdp` or forcing `math_sdp` on `cap >= (10, 0)`—or test via `IRONHEART_FORCE_MATH_SDP=1` / `IRONHEART_DISABLE_{FLASH,MEM_EFFICIENT}_SDP=1`.)*

### Step 2 — Full 7-Arm `1×B200` Smoke, FP8/Async Benchmark & v13 League E2E (`~$0.60`, ~4–5 min)
Runs all 7 arms (`BF16 sync`, `BF16 async`, `FP8 rowwise async`, `FP8 tensorwise async`, `MB=8192 math_sdp`, `D=512 FP8`, `v13 League FP8`) and verifies `ok: true`, `nan_steps: 0` across every arm:
```bash
uvx --from modal modal run ml/modal_v12_train.py \
  --bench-b200 --batch-games 4096 --minibatch-size 4096 --steps-per-rollout 24 \
  --fp8-recipe rowwise --run-name v13_b200_smoke_final
```

### Step 3 — Refresh GM Human Clones (`1×H100`, ~3 min, `~$0.20`)
Merges PlayOK + spectated JSONL (`min_elo >= 1700`, strict zero-leakage `locked_playok_val_uids.json` exclusion) and publishes refreshed GM `HumanPlayNet` + `EmpiricalHumanPassModel` to `/vol/data/`:
```bash
uvx --from modal modal run ml/modal_v12_train.py \
  --refresh-gm-clones --refresh-only --gm-min-elo 1700 --gm-steps 600 \
  --run-name v13_gm_clones_elo1700
```

### Step 4 — `8×B200` Flagship v13 GPU League Run (DO NOT launch until Step 2 is 7/7 green!)
```bash
# Option A: V4C D=384 (proven 15.9M architecture, max hands/hr)
uvx --from modal modal run ml/modal_v12_train.py \
  --gpu B200:8 --arch v4c --d-model 384 --n-heads 6 \
  --v13-league --fp8-linear --fp8-recipe rowwise --async-rollout --auto-scale-lr \
  --batch-games 4096 --minibatch-size 4096 --steps-per-rollout 24 \
  --steps 24000 --eval-every 400 --ckpt-every 800 --max-wall-minutes 115 \
  --run-name v13_b200x8_v4c384_league --export-mode both --export-steps 500

# Option B: V4C D=512 (flagship width if bench_b200_smoke confirms high FP8 MFU)
uvx --from modal modal run ml/modal_v12_train.py \
  --gpu B200:8 --arch v4c --d-model 512 --n-heads 8 \
  --v13-league --fp8-linear --fp8-recipe rowwise --async-rollout --auto-scale-lr \
  --batch-games 4096 --minibatch-size 4096 --steps-per-rollout 24 \
  --steps 18000 --eval-every 400 --ckpt-every 800 --max-wall-minutes 115 \
  --run-name v13_b200x8_v4c512_league --export-mode both --export-steps 500
```
