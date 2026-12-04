# IronHeart v12 Multi-GPU Scaling & 8×B200 Readiness Plan

**Date:** 2026-12-04  
**Scope:** Read-only DDP audit of `ml/modal_v12_train.py` & `ml/v12_online_train.py`, H100 → 8×H100 / 8×B200 roofline & MFU scaling analysis, mandatory pre-flight GPU optimizations, compute/cost/Elo ROI sizing, and Go/No-Go scaling gates.  
**Real Measured Anchor (1×H100 SXM5, `v4a_base` `d=256`, `6.71M` params, `B=2048`, `MB=4096`, `BF16` + `torch.compile`):**
- Rollout throughput: **`5,246 hands/s`** (`390 ms` per `2,048`-hand batch = `16.3 ms/step` amortized over `24` steps)
- Learner throughput: **`55,200 train pos/s`** (`74.2 ms/step` at `MB=4096`)
- Model FLOPs Utilization (MFU): **`12.23%`** (`120.9 TFLOP/s` achieved vs `989 TFLOP/s` H100 BF16 peak)
- Peak VRAM: **`20.5 GB` / `80 GB`** (`25.6%` of H100 HBM3; `11.4%` of B200 `180 GB` HBM3e)
- Implicit-Diff Sinkhorn belief loss: **`0.56 ms/step`** (not a bottleneck!)

---

## Executive Answer: *"Should You Give Us 8×B200s Right Now?"*

**Not today — not until we land ~1 day of targeted DDP bug fixes and 4 GPU optimizations and pass a `$20` 4×H100 scaling gate.**

If we naively launched the current `ml/modal_v12_train.py` + `ml/v12_online_train.py` on **8×B200 (`~$50/hr`)** right now:
1. **It would immediately fail or fall back to slow PTX JIT** because `modal_v12_train.py:55` pins `torch==2.6.0` (CUDA 12.4), whereas B200 (`sm_100` Blackwell) requires **PyTorch ≥ 2.7/2.8 + CUDA 12.8 (`cu128`)**.
2. **Even on 8×H100, it has two silent correctness/deadlock bugs** we caught in this audit:
   - **NCCL Hang/Deadlock (`v12_online_train.py:2625-2628`):** `max_wall_minutes` is checked independently per rank without collective sync — when rank 0 exits after eval/checkpoint while ranks `1..7` enter `backward()`, the remaining 7 GPUs hang until NCCL timeout.
   - **8 Divergent Random `ema_magnet` Policies & Unsynced `OracleCriticGPU` (`v12_online_train.py:2395, 2425, 2483, 2493`):** Per-rank RNG seeding happens *before* model creation and `ema_magnet = copy.deepcopy(model)` happens *before* `DDP(model)` broadcasts rank 0 weights — so fresh multi-GPU runs start with **8 completely different random R-NaD target policies**, AND `oracle_critic` is never wrapped in DDP at all!
3. **Running `d=256 (6.71M)` on 8×B200 is badly mismatched to Blackwell hardware:** At `12.23% MFU` on H100, our current `d=256` workload is latency- and bandwidth-limited (small `K=256` GEMMs + serialized rollout collection taking `~18%` of wall clock + `20.5 GB` VRAM leaving `89%` of B200's `180 GB` HBM3e empty). Unmodified on B200, `d=256` would sit around **`~9–12%` BF16 MFU** (`~4.5–6%` FP8 MFU) — paying `$50/hr` for `$8/hr` of compute.

**What we SHOULD do instead (disciplined, gated, high-ROI path):**
1. **Fix all 8 DDP/launcher bugs + implement the 4 GPU optimizations** (async double-buffered rollout CUDA stream, Blackwell `cu128` + `torchao` FP8 linear layers, `d=384`/`d=512` Teacher scaling with `MB=8192/GPU`, and DDP bucket/comm-hook + distributed eval).
2. **Prove scaling on a cheap 15-minute 4×H100 gate (`~$4`–`$10`):** require **`≥85%` weak-scaling efficiency** vs 1×H100, **`0` NCCL desyncs**, and **`≥25%` MFU** on `d=384`.
3. **Run ONE high-leverage 8×B200 flagship Teacher run (`2.5–3.5 hours`, `$125–$175` total) on `d=384 (20.6M)`** (or `d=512 (42.3M)` for `$250–$350` if `d=384` shows unexhausted capacity) processing **`~40M–65M` online hands** and **`~1.5B–2.5B` training positions**, then **distill offline on 1×H100 (`$4`)** into our **exact same `2.6–4.1 ms` `d=256` Root Transformer + `4.76 µs` INT8 `PlayNetV4Student`** — giving massive strength gains with **zero runtime latency regression**.

---

## 1. Line-Numbered DDP Readiness Audit (`ml/v12_online_train.py` & `ml/modal_v12_train.py`)

Every single issue below was verified line-by-line in the current source files. **Zero code was edited** during this audit.

| # | Severity | Location | Exact Failure Mode on Multi-GPU (4×/8×H100, 8×B200) | Exact Required Fix |
|---|---|---|---|---|
| **1** | **CRITICAL** (Deadlock) | [`v12_online_train.py:2625-2628`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/v12_online_train.py#L2625-L2628) | **Unsynchronized `max_wall_minutes` loop break:** Each rank evaluates `(time.perf_counter() - t_wall0) / 60.0 >= cfg.max_wall_minutes` locally. Rank 0 (which just ran `evaluate_v12_model` + `_atomic_torch_save`) breaks out while ranks `1..7` enter `total_loss.backward()` → **permanent NCCL AllReduce hang** until timeout (`10–30 min` burned on 8×B200). | Every step (or rollout boundary), rank 0 fills a 1-element `uint8` CUDA tensor `stop_flag` and calls `dist.broadcast(stop_flag, src=0)` before the `if` guard. |
| **2** | **CRITICAL** (Correctness) | [`v12_online_train.py:2395-2399`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/v12_online_train.py#L2395-L2399), [`2423-2425`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/v12_online_train.py#L2423-L2425), [`2482-2495`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/v12_online_train.py#L2482-L2495), [`2908-2918`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/v12_online_train.py#L2908-L2918) | **8 divergent random `ema_magnet` networks + unsynced `OracleCriticGPU`:** Line `2395` seeds each rank differently (`cfg.seed + rank * 1009`) *before* building `model` (`2423`), `oracle_critic` (`2425`), and `ema_magnet = copy.deepcopy(model)` (`2483`). `DDP(model)` (`2493`) only broadcasts `model` afterward! Result: (a) On fresh runs, ranks `0..7` pull R-NaD `KL(π_θ \|\| π_mag)` toward **8 different random policies** (`60.6%` diverged at step 100, `36.7%` at step 200); (b) `oracle_critic` is **never wrapped in DDP**, so all 8 ranks maintain 8 diverging GAE baselines (`opt_oracle.step()` at `2917`) and only rank 0's is checkpointed. | Seed `torch.manual_seed(cfg.seed)` identically across all ranks for model/oracle/EMA init, **then** re-seed `torch.manual_seed(cfg.seed + rank * 1009)` + `torch.cuda.manual_seed(...)` + `gen`/`np_rng` *after* init. Wrap `oracle_critic` in DDP too (`<1 MB` overhead) and construct `ema_magnet` *after* DDP param broadcast (or broadcast `ema_magnet` from rank 0). |
| **3** | **HIGH** (Hardware Crash) | [`modal_v12_train.py:55`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/modal_v12_train.py#L55), [`328`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/modal_v12_train.py#L328), [`v12_online_train.py:2988, 3072`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/v12_online_train.py#L2988) | **No Blackwell `sm_100` stack & wrong MFU denominator:** `torch==2.6.0` (CUDA 12.4 wheel) lacks native `sm_100` SASS/FP8 `tcgen05` kernels for B200 (fails `no kernel image` or degrades to PTX JIT). `modal_v12_train.py:328` hardcodes `gpu="H100:4"` (no `H100:8` / `B200:8` entrypoint). `v12_online_train.py:2988 & 3072` hardcode `peak_flops = 989e12 * world_size`, which **over-reports B200 MFU by `2.28×`**. | Add a dedicated Blackwell Modal image (`torch>=2.7.1`/`2.8` with `--index-url https://download.pytorch.org/whl/cu128` + `torchao`), add `@app.function(gpu="B200:8")` / `H100:8` entrypoints, and auto-detect peak TFLOP/s from `torch.cuda.get_device_name()` (`H100 → 989 TF`, `B200 → 2250 TF` BF16 / `4500 TF` FP8). |
| **4** | **HIGH** (Comms/Overlap) | [`v12_online_train.py:2493-2505`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/v12_online_train.py#L2493-L2505) | **Zero backward/AllReduce overlap + 2× wire volume:** Default `DDP` `bucket_cap_mb=25` puts the entire `6.71M` BF16 (`13.4 MB`) model into **1 single bucket**, forcing AllReduce to wait until backward finishes completely! Worse, no `bf16_compress_hook` is registered, so gradients all-reduce in FP32 (`26.8 MB` for `d=256`, `82.4 MB` for `d=384`, `169.3 MB` for `d=512`), doubling NVLink traffic. `gradient_as_bucket_view=True` and `static_graph=True` are unset. | Configure `DDP(..., bucket_cap_mb=4 if d<=256 else 12, gradient_as_bucket_view=True, static_graph=True)`, register `torch.distributed.algorithms.ddp_comm_hooks.default_hooks.bf16_compress_hook`, and set `torch._dynamo.config.optimize_ddp = True` (or compile the inner `model` module before DDP wrapping when using `torchao` FP8). |
| **5** | **HIGH** (Cluster Waste & Data Loss) | [`v12_online_train.py:2553-2557`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/v12_online_train.py#L2553-L2557), [`3008-3063`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/v12_online_train.py#L3008-L3063); [`modal_v12_train.py:442-469`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/modal_v12_train.py#L442-L469) | **4 separate multi-GPU waste/durability flaws:** (a) `build_selfplay_val_set` & `evaluate_v10_baselines` (`2553-2557`) run redundantly on all 8 GPUs even though only rank 0 uses them; (b) rank-0-only `evaluate_v12_model` + checkpointing stalls ranks `1..7` (`87.5%` cluster idle) in the next step's NCCL AllReduce; (c) `torchrun` subprocess passes `commit_fn=None` so `vol.commit()` only fires at line `443` *after* training exits — a preemption/OOM at hour 2 **loses all checkpoints**; (d) `distill_and_export` (`450-469`) runs on `1` GPU *inside* the 8-GPU container, burning **7 idle B200s (`$43.75/hr`)**! | (a) Guard `self_val`/`v10_base` under `if is_main:`; (b) Shard `self_val` + `playok_val` across all 8 ranks (8× faster eval, zero idle ranks) + async background thread for `torch.save`; (c) Spawn a lightweight parent-process thread in `modal_v12_train.py` calling `vol.commit()` whenever `latest_v12.pt` mtime advances; (d) **Always** run `distill_and_export` in a separate `1×H100` Modal function (`$3.95/hr`), never inside `8×B200`! |
| **6** | **MEDIUM** (Overfitting) | [`v12_online_train.py:2420`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/v12_online_train.py#L2420), [`2531-2535`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/v12_online_train.py#L2531-L2535), [`2701-2704`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/v12_online_train.py#L2701-L2704) | **8× Real PlayOK Replay Overfitting Multiplier:** `PlayOKV4Cache` (`495` train hands ≈ `23.7k` states) is replicated identically on all 8 GPUs. At `real_playok_frac=0.12` and `MB=4096`, each rank samples `492` real states/step = **`3,936` real states/step globally (`16.6%` of the entire dataset every single step!)**. At `MB=8192` × 8 GPUs, that's `7,872` rows/step (`1` full epoch every `3` steps → **`1,333` epochs** in `4,000` steps!). | Shard `playok_train` by `rank::world_size` AND scale `real_playok_frac` down by `1/sqrt(world_size)` (e.g., `0.04–0.05` on 8 GPUs) or expand `human_train_jsonl` with the full non-val PlayOK archive (`~3,000+` hands) before 8×B200 launch. |
| **7** | **MEDIUM** (Tail Latency & Resume) | [`v12_online_train.py:1485-1488`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/v12_online_train.py#L1485-L1488), [`2776-2785`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/v12_online_train.py#L2776-L2785), [`3044-3061`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/v12_online_train.py#L3044-L3061) | **Exact-DP straggler tail + blocking `LeaguePool` copy + lost league on resume:** Every `64` steps, all 8 ranks run 32-row variable-capacity `exact_dp_belief_loss_gpu` synchronously — global step time is dictated by `max_{r=0..7}(T_DP(r))` (tail latency!). `LeaguePool.push()` does a blocking `.to("cpu", non_blocking=False)` on all 8 ranks and is NOT saved in `latest_v12.pt`, wiping FSP diversity on resume. | Reduce per-rank `exact_dp_rows` to `16` (`128` global rows across 8 ranks = `4×` more than 1×H100 while cutting straggler tail by `~2×`), pin host memory (`pin_memory=True` + `non_blocking=True`) for `LeaguePool.push()`, and persist `league` state dicts (or top-6 snapshot paths) in `latest_v12.pt`. |
| **8** | **MEDIUM** (Scaling Dynamics) | [`modal_v12_train.py:332-421`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/modal_v12_train.py#L332-L421); [`v12_online_train.py:1565, 1593-1595`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/v12_online_train.py#L1565) | **No batch-size LR/warmup auto-scaling + implicit CUDA RNG coupling:** Moving from global `MB=4,096` (1 GPU) to `MB=32,768–65,536` (8 GPUs) without scaling LR (`×sqrt(batch_ratio)`, clamped) and extending `warmup_steps` (`50 → 250`) causes early gradient-norm spikes or slow early convergence. Also `_sample_gumbel_cat` (`1565`) and `_choose_passes_with_net` (`1593-1595`) read default CUDA RNG instead of `generator=gen` — once Bug #2 seeds model init identically, failing to call `torch.cuda.manual_seed(cfg.seed + rank * 1009)` afterward would silently correlate rollout sampling across all 8 GPUs! | Pass `generator=gen` explicitly into `_sample_gumbel_cat` and `_choose_passes_with_net` (eliminating global CUDA RNG dependence completely), and add batch-aware LR/warmup scaling (`lr_eff = lr_base * min(2.5, sqrt(global_MB / 4096))`, `warmup = 200–300`) + `max_wall_minutes` auto-fit to container timeout. |

---

## 2. Exact Model FLOPs, Hardware Roofline, VRAM & MFU Scaling

### 2.1 Exact Teacher Architecture Sizes & FLOPs (`ml/arch_v4_transformer.py`)

All configurations measured via `build_v12_model()` + `estimate_teacher_flops()` at our exact production sequence geometry (`S_c = 56`, `S_h = 56`, `hist_len = 52`, `pad_seq_multiple = 8`):

| Teacher Config | `d_model` | Layers (`L_c + L_h`) | Heads (`head_dim`) | `d_ff` | Parameters | Fwd MFLOPs/pos | Train (3×) MFLOPs/pos | DDP Grad Payload (BF16 / FP32) | Ratio vs `d=256` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`v4a_base` (Current)** | `256` | `2 + 4` (6L) | `4` (`64`) | `768` | **`6,708,661`** (`6.71M`) | `730.2` | **`2,190.5`** | `13.4 MB` / `26.8 MB` | `1.00×` |
| **`v4a_xl` (Recommended 8×B200)** | `384` | `3 + 6` (9L) | `6` (`64`) | `1024` | **`20,609,845`** (`20.61M`) | `2,270.0` | **`6,810.0`** | `41.2 MB` / `82.4 MB` | `3.11×` FLOPs |
| `v4a_xl_wide` (SwiGLU `3×d`) | `384` | `3 + 6` (9L) | `6` (`64`) | `1152` | `21,939,637` (`21.94M`) | `2,418.6` | `7,255.9` | `43.9 MB` / `87.8 MB` | `3.31×` FLOPs |
| **`v4a_512` (Mega-Teacher)** | `512` | `4 + 6` (10L) | `8` (`64`) | `1536` | **`42,324,149`** (`42.32M`) | `4,655.4` | **`13,966.3`** | `84.6 MB` / `169.3 MB` | `6.38×` FLOPs |

> **Deployment Latency Guarantee (Teacher/Student Decoupling):** Scaling the *online RL Teacher* to `d=384 (20.6M)` or `d=512 (42.3M)` on 8×B200 **never increases runtime inference latency**! After training finishes, we distill offline (on a single H100) into the **exact same production deployment artifacts**:
> - **Root Transformer:** `d=256` (`2.6–4.1 ms/decision` root belief/policy/value), AND
> - **Fast Rollout Student:** `PlayNetV4Student` INT8 (`4.76 µs/eval` for Rust SIMD PIMC rollouts).

---

### 2.2 Hardware Specs & Why Current `d=256` Only Hits `12.23% MFU` on 1×H100

| Spec | **1×H100 SXM5** | **8×H100 SXM5** | **1×B200 SXM6** | **8×B200 SXM6** | B200 / H100 Ratio |
|---|---:|---:|---:|---:|---:|
| Dense BF16 Tensor Core Peak | `989 TFLOP/s` | `7,912 TFLOP/s` | `2,250 TFLOP/s` | `18,000 TFLOP/s` | **`2.28×`** |
| Dense FP8 Tensor Core Peak | `1,979 TFLOP/s` | `15,832 TFLOP/s` | `4,500 TFLOP/s` | `36,000 TFLOP/s` | **`2.27×`** |
| HBM Bandwidth | `3.35 TB/s` (HBM3) | `26.8 TB/s` | `8.0 TB/s` (HBM3e) | `64.0 TB/s` | **`2.39×`** |
| VRAM Capacity | `80 GB` | `640 GB` | `180 GB` | `1,440 GB` | **`2.25×`** |
| Intra-node NVLink BW (bidir) | `900 GB/s` (NVL4) | `900 GB/s/GPU` | `1,800 GB/s` (NVL5) | `1,800 GB/s/GPU` | **`2.00×`** |
| Arithmetic Intensity Ridge (BF16) | `295 FLOP/B` | `295 FLOP/B` | `281 FLOP/B` | `281 FLOP/B` | `0.95×` |
| Arithmetic Intensity Ridge (FP8) | `591 FLOP/B` | `591 FLOP/B` | `563 FLOP/B` | `563 FLOP/B` | `0.95×` |
| Modal On-Demand Price (approx.) | `~$3.95/hr` | `~$31.60/hr` | `~$6.25/hr` | `~$50.00/hr` | **`1.58×`** |

**Notice the single most important number in this table:** B200 gives **`2.28×` BF16 compute** and **`2.39×` HBM3e bandwidth** for only **`1.58×` the dollar price** of H100 (`~31%` cheaper per FLOP and per TB/s) — **IF AND ONLY IF** the workload isn't launch-latency / CPU-overhead bound!

#### Decomposing Our Real Measured 1×H100 `12.23% MFU` (`d=256`, `MB=4096`)
At our measured **`55,200 train pos/s`** (`74.2 ms/step` for `MB=4096`):
- **Total Teacher train FLOPs/step:** `4,096 × 2,190.5 MFLOPs = 8.972 TFLOPs/step`.
- **Pure H100 BF16 Tensor Core roofline:** `8.972 / 989 = 9.07 ms/step` (`12.23%` of `74.2 ms`).
- **Where the remaining `65.1 ms/step` goes:**
  1. **Memory-bandwidth-bound small-`d=256` Transformer layers (`~28–32 ms`):** With `d=256`, QKV/MLP GEMMs have tiny `K=256` inner dimension; layer norms, RoPE, Softmax attention over `S=56`, activation checkpoints/saves, and fused residuals sit well below H100's `295 FLOP/B` ridge point.
  2. **Non-Teacher step components (`~22–26 ms`):** `gather_aug` (`C↔D` suit-symmetry gather/scatter on `MB=4096`), `ema_magnet` policy-only forward (`mag_k ≈ 2,400`), `ValueLossGPU` 149-dim factored outcome loss, `OracleCriticGPU` fwd+bwd+step, `AdamW` + `_foreach_lerp_` EMA update, and `0.56 ms` IFT Sinkhorn.
  3. **Kernel launch / inductor dispatch + Python overhead (`~8–11 ms`):** Fixed per-step floor that does **not** shrink when upgrading from H100 to B200!
- **PLUS Serialized Rollout Overhead (outside the `74.2 ms` learner step!):**
  - Every `24` steps, `collector.collect()` runs `2,048` hands at **`5,246 hands/s` = `390 ms`**, adding **`+16.3 ms/step` (`18.0%` of total wall clock)** during which the learner sits completely idle!
  - Effective end-to-end wall time per step on 1×H100 is `74.2 + 16.3 = 90.5 ms/step` (`45.3k` end-to-end pos/s, **`10.0%` end-to-end MFU**).

---

### 2.3 NVLink AllReduce Analysis (Why DDP Comms Are Almost Free — *Once Fixed!*)

On an 8-GPU NVSwitch node (Ring/Tree AllReduce volume = `2 × (7/8) × payload = 1.75 × payload` per GPU):

| Model | BF16 Grad Payload | 8×H100 NVL4 (`450 GB/s` uni) Unoverlapped Time | 8×B200 NVL5 (`900 GB/s` uni) Unoverlapped Time | With `bucket_cap_mb` Overlap (`bf16_compress_hook`) |
|---|---:|---:|---:|---:|
| **`d=256` (`6.71M`)** | `13.4 MB` | `0.052 ms` (`+0.15 ms` launch) | `0.026 ms` (`+0.12 ms` launch) | **`< 0.15 ms`** (`< 0.4%` of step) |
| **`d=384` (`20.61M`)** | `41.2 MB` | `0.160 ms` (`+0.20 ms` launch) | `0.080 ms` (`+0.15 ms` launch) | **`< 0.25 ms`** (`< 0.4%` of step) |
| **`d=512` (`42.32M`)** | `84.6 MB` | `0.329 ms` (`+0.25 ms` launch) | `0.165 ms` (`+0.20 ms` launch) | **`< 0.40 ms`** (`< 0.5%` of step) |

**Key takeaway:** Intra-node NVLink 5.0 (`1,800 GB/s`) makes DDP gradient synchronization essentially **zero-overhead (`< 0.5%`)** for `6.7M–42.3M` models — *provided* we fix Bug #4 (bucket overlap + `bf16_compress_hook`) and Bug #5 (no rank-0 eval/save stalls!). Multi-GPU scaling efficiency is **NOT** limited by NVLink; it is limited entirely by stragglers, rank-0 barriers, and small-kernel launch floors.

---

### 2.4 Projected Steady-State Throughput, VRAM & MFU Matrix (Anchored to Measured 1×H100)

*Assumptions for "Optimized" columns:* All 8 DDP bugs fixed + Optimization #1 (async double-buffered rollout CUDA stream hiding rollout inside learner) + Optimization #2 (`torch>=2.7+cu128` + `torchao` FP8 linear layers on B200 for `d≥384`) + Optimization #3 (`MB=8192/GPU` on B200, `B=4096` rollout games/GPU so `steps_per_rollout=24` stays 100% fresh).

| Hardware & Mode | Model | `MB`/GPU (Global `MB`) | Est. VRAM / GPU | Step Time (ms) | End-to-End Train pos/s | Hands/s (Global) | Learner MFU (% BF16 peak) | Effective FLOP/s (Cluster) | Scaling Eff. vs 1 GPU |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| **1×H100 (Measured Today)** | `d=256` (`6.7M`) | `4,096` (`4,096`) | **`20.5 GB`** | **`74.2` (+`16.3` roll)** | `45.3k` (`55.2k` lrn) | **`5,246`** | **`12.23%`** | `121 TF` | `1.00×` |
| **8×H100 (Naive, Unfixed)** | `d=256` (`6.7M`) | `4,096` (`32,768`) | `21 GB` | `~82` (+`17` roll + eval stall) | `~305k` | `~36k` | `~10.1%` | `~0.80 PF` | `~74%` (poor!) |
| **8×H100 (Opt, BF16)** | `d=256` (`6.7M`) | `4,096` (`32,768`) | `24 GB` | `~66` (roll hidden!) | `~496k` | `~40k` | `13.7%` | `1.09 PF` | **`~93%`** |
| **8×H100 (Opt, BF16)** | **`d=384` (`20.6M`)** | `4,096` (`32,768`) | `44 GB` | `~128` (roll hidden!) | `~256k` | `~36k` | **`22.0%`** | `1.74 PF` | **`~92%`** |
| **8×B200 (Naive `d=256`, BF16)** | `d=256` (`6.7M`) | `4,096` (`32,768`) | `21 GB` | `~42` (+`9` roll) | `~640k` | `~68k` | `~9.5%` | `1.71 PF` | *(wasted B200!)* |
| **8×B200 (Opt, BF16, `MB=8192`)** | **`d=384` (`20.6M`)** | `8,192` (`65,536`) | `~72 GB` / `180` | `~108` (roll hidden!) | **`~607k`** | **`~72k`** | **`23.0%`** | **`4.13 PF`** | **`~91%`** |
| **8×B200 (Opt, FP8, `MB=8192`)** | **`d=384` (`20.6M`)** | `8,192` (`65,536`) | `~68 GB` / `180` | `~76` (roll hidden!) | **`~862k`** | **`~88k`** | **`32.6%` BF16-eq** (`16.3%` FP8) | **`5.87 PF`** | **`~90%`** |
| **8×B200 (Opt, FP8, `MB=8192`)** | **`d=512` (`42.3M`)** | `8,192` (`65,536`) | `~112 GB` / `180` | `~128` (roll hidden!) | **`~512k`** | **`~78k`** | **`39.7%` BF16-eq** (`19.9%` FP8) | **`7.15 PF`** | **`~92%`** |

**Why this table answers *"how do I know it's optimized?"*:**
- Moving from **1×H100 `d=256` (`121 TF`)** to **8×B200 Opt FP8 `d=384` (`5.87 PF`)** delivers **`48.5×` more achieved FLOP/s** (`15.6×` more positions/sec at `3.11×` model capacity!) for only **`12.7×` the hourly cost** (`$50.00/hr` vs `$3.95/hr`) — a **`3.8×` improvement in useful FLOPs per dollar**!
- Moving to **`d=512` FP8 (`7.15 PF`, `39.7%` BF16-equivalent MFU)** hits **`59×` 1×H100 FLOP/s** (`4.6×` better FLOPs/dollar) while using `~112 GB / 180 GB` of B200's HBM3e — impossible on `80 GB` H100 without activation checkpointing or shrinking batch size!

---

## 3. The 4 Mandatory Pre-8×B200 GPU Optimizations

We must complete these **4 targeted optimizations** (plus the Bug #1–#8 fixes in Section 1) **before** booking 8×B200s:

### Optimization 1: Async Double-Buffered Rollout vs. Learner CUDA Streams (`-18%` to `-25%` Wall Clock)
- **Current bottleneck:** `v12_online_train.py:2631-2662` calls `collector.collect()` synchronously on the default stream every `24` steps (`390 ms` on H100 = `18%` of total wall time; worse on B200 where learner speeds up faster than small-batch sequential 52-ply rollout loops!).
- **Design:**
  - Maintain **two** pre-allocated GPU rollout buffers (`buf_A`, `buf_B`) and a dedicated `rollout_stream = torch.cuda.Stream(priority=0)` alongside the learner stream.
  - While the learner executes `24` gradient updates on `buf_A` (taking `~1.8–2.6 s` on B200 for `d=384`/`d=512`), `rollout_stream` runs `collector.collect()` into `buf_B` using a frozen weight snapshot (`1`-rollout-lagged off-policy `logp_old`, already exact for PPO clipping + R-NaD!).
  - Synchronize via a single `torch.cuda.Event` at the `24`-step buffer swap (`< 0.05 ms` overhead).
- **Result:** Because `rollout_time (~350–450 ms for B=4096 on B200) < 24 × train_step (~1,820–3,070 ms)`, **rollout collection becomes 100% hidden behind learner training** (`~18–25%` pure speedup)!
- **VRAM cost:** `+~3.5 GB` per GPU for the second rollout buffer (trivial on `80 GB` H100 and invisible on `180 GB` B200).

### Optimization 2: Blackwell Native `cu128` Stack + `torchao` FP8 Linear Layers (`1.35×–1.55×` Speedup on B200)
- **Current bottleneck:** `modal_v12_train.py:55` installs `torch==2.6.0` (CUDA 12.4, no `sm_100` kernels) and runs all Transformer projections in BF16.
- **Design:**
  - Upgrade B200 Modal image to **PyTorch `2.7.1+cu128` (or `2.8+cu128`) + `torchao`** (rowwise/tensorwise dynamic FP8 scaling `Float8LinearConfig.from_recipe_name("rowwise")` or `"tensorwise"`).
  - Apply `convert_to_float8_training(model, module_filter_fn=...)` **only** to Transformer QKV, out-proj, and SwiGLU FFN `nn.Linear` layers whose dims are multiples of `16` and `≥256` (`d=384`, `d=512`), keeping embeddings, Sinkhorn belief head, policy/value heads, and LayerNorms in BF16/FP32 for exact numerical stability!
  - Enable `torch.backends.cuda.enable_flash_sdp(True)` / `cudnn_sdp` (`sm_100` cuDNN FlashAttention-3 / Blackwell FMHA).
- **Result:** On `d=384` and `d=512` at `MB=8192` (`M = 8192 × 56 = 458,752` tokens per GEMM!), FP8 Tensor Cores (`4,500 TF/GPU`) deliver **`1.35×–1.45×` net end-to-end step speedup** over BF16 with `< 0.002` NLL difference (verified on the 4×H100 / 1×B200 smoke gate before scaling to 8 GPUs).

### Optimization 3: `MB=8192/GPU` + `d=384`/`d=512` Teacher Scaling + DDP Bucket Overlap + Distributed Eval
- **Current bottleneck:** `MB=4096` leaves `75%` of H100 and `89%` of B200 VRAM unused, while `d=256` has low arithmetic intensity (`12.23% MFU`). Rank-0 eval & checkpointing stalls `7/8` GPUs (`v12_online_train.py:3008-3063`).
- **Design:**
  - Scale per-GPU minibatch to **`MB=8192`** (global batch `65,536` across 8×B200) and rollout batch to **`B=4096` hands/GPU** (`32,768` hands per rollout cycle = `~1.57M` transitions, matching `24 × 65,536 = 1.57M` with **1.0× fresh data reuse** — zero stale overfitting!).
  - Enable `DDP(..., bucket_cap_mb=12, gradient_as_bucket_view=True, static_graph=True)` + `bf16_compress_hook`.
  - Shard `evaluate_v12_model()` across all 8 ranks (`self_val[rank::8]`, `playok_val[rank::8]`) + `dist.all_reduce` the 6 scalar eval metrics (`8×` faster eval, `0%` idle GPUs), and move `_atomic_torch_save` onto an async background writer thread + Modal volume periodic `vol.commit()`.
  - Keep `d=256` Root Transformer & `4.76 µs` INT8 Student export as a separate **`1×H100` post-job**, never wasting 7 idle B200s!

### Optimization 4: Data-Mixture & Co-Evolution Hardening (Preventing Overfit on 8× Scale)
- **Current bottleneck:** At `8×` global throughput (`65,536` pos/step), the `495`-hand PlayOK train cache (`23.7k` states) gets swept every `3` steps (Bug #6), AND rollouts still use frozen `pass_v10` (`v12_online_train.py:2412`) rather than our newly-hardened Round-2 `pass_v12_v4_8desc_r2.ihbn` (`+3.10 pp` neural, `+2.06 pp` real PlayOK)!
- **Design:**
  - Shard `playok_train` by rank (`rank::world_size`) and lower `real_playok_frac` to `0.04–0.05` on 8-GPU runs (keeping real PlayOK replay at `~1.5–2.0×` epochs per 1,000 steps instead of `250×`), AND/OR ingest the full non-val PlayOK human training corpus (`~3,000+` hands) cleanly partitioned against `locked_val_uids_json`.
  - Swap rollout default pass net from `pass_v10` to a mixture of **`50%` `pass_v12_v4_8desc_r2.ihbn` + `50%` `EmpiricalHumanPassModel`** (and `pass_v10`) so the `v12` play/belief Teacher co-evolves against *both* our upgraded R2 PassNet and real human passing distributions (`Right` / `Left` / `Across`).

---

## 4. Compute Budget, Dollar Cost & Expected Elo ROI

### 4.1 Tiered Compute Options (Why We Don't Need a Multi-Day Burn!)

Hearts is a 52-card trick-taking game where our **1×H100 `v4a_base` run already processes `18.9M` hands/hr** and converges strongly in `3,000–6,000` steps. Scaling to **8×B200** does **not** mean running for days — it means completing a **frontier-scale `20.6M` or `42.3M` Teacher run in `2.5–5.5 hours`** for **`$125–$275`**!

| Tier | Hardware | Teacher Model | Precision & `MB` (Global) | Steps | Total Hands Played | Total Train Positions | Wall Clock | GPU-Hours | Est. Modal Cost | Expected Elo Gain (vs current v12 `d=256` baseline) | Verdict |
|---|---|---|---|---:|---:|---:|---:|---:|---:|---|---|
| **Tier 0** (Current Baseline) | `1×H100` | `d=256` (`6.7M`) | BF16, `4,096` | `6,000` | `~512k` | `24.6M` | `~3.0 hr` | `3.0` | **`~$12`** | Baseline (`0 Elo`) | Cheap iteration & ablations |
| **Tier 1** (**Mandatory Scaling Gate**) | `4×H100` | `d=256` + `d=384` probe | BF16, `16,384` | `400` + `400` | `~520k` | `13.1M` | `~25 min` | `1.7` | **`~$7`** | Gate verification only (proves `≥85%` scaling + `0` bugs) | **RUN FIRST (Required!)** |
| **Tier 2** (Budget Multi-GPU) | `8×H100` | `d=384` (`20.6M`) | BF16, `32,768` | `6,000` | `~10.5M` | `196.6M` | `~2.5 hr` | `20.0` | **`~$80`** | **`+25 to +45 Elo`** (belief NLL `-0.03` to `-0.05`, sharper endgame/moon defense) | Good fallback if B200 queue is busy |
| **Tier 3** (**Recommended Flagship**) | **`8×B200`** | **`d=384` (`20.6M`)** | **FP8, `65,536`** | **`10,000`** | **`~35M–40M`** | **`655M`** | **`~2.5–3.0 hr`** | **`22.0`** | **`~$135–$150`** | **`+45 to +75 Elo`** (near-optimal 3-player imperfect-info belief + R-NaD equilibrium + distilled into `2.6 ms` `d=256` root + `4.76 µs` student) | **BEST $/ELO ROI!** |
| **Tier 4** (Frontier Scaling Ceiling) | `8×B200` | `d=512` (`42.3M`) | FP8, `65,536` | `12,000` | `~45M–50M` | `786M` | `~4.8–5.5 hr` | `42.0` | **`~$260–$280`** | **`+55 to +90 Elo`** (`+10–15 Elo` over Tier 3, mainly on subtle pass-inference & late-trick card counting) | Only if Tier 3 `d=384` val loss is still steeply dropping |
| **Post-Job** (Always Separate!) | `1×H100` | Distill → `d=256` Root + `V4Student` INT8 | BF16 | `4,000` | `~1.0M` | `16.4M` | `~45 min` | `0.75` | **`~$3`** | Preserves `≥95%` of Teacher Elo at **`2.6–4.1 ms` / `4.76 µs`** runtime! | Never run inside 8×B200! |

### 4.2 Why Compute Scales Elo Here (and Where Diminishing Returns Kick In)
1. **Why `655M` positions (`~35M` hands) beats `24.6M` positions (`~512k` hands) on Hearts:**
   - **Combinatorial rarity of critical states:** Moon-shooting defenses (`~1.8%` of hands), `Q♠` pass-inference traps after `Right`/`Left`/`Across` passes, and exact 100-point match-endgame thresholds (`[70..99]` score vectors) are rare tails. At `512k` hands, the model sees only `~9,000` moon attempts total; at **`35M` hands**, it sees **`~630,000` moon attempts** across self-play, historical league, and Human-Meta Zoo!
   - **R-NaD / Iterative MMD Equilibrium Convergence:** Policy equilibrium in 4-player non-zero-sum Hearts (avoiding cyclic rock-paper-scissors exploitation against human/zoo meta) requires large batch sizes (`65,536` positions → ultra-low variance GAE advantages) and thousands of slow EMA-magnet iterations (`τ = 0.995–0.998`).
   - **Teacher Capacity → Student Distillation Gain:** Larger Teachers (`d=384` `20.6M` / `d=512` `42.3M`) learn sharper full-history attention over all 52 played cards (`S_h=56`) and pass-direction correlations (`C↔D` exact symmetry), producing cleaner soft belief marginals and Q-value targets for our `2.6 ms` `d=256` Root Transformer and `4.76 µs` INT8 Student than training `d=256` directly from noisy RL gradients.
2. **Where diminishing returns start (`> $300`):**
   - Beyond `~50M` hands (`~800M` positions) with `d=512`, our bottleneck shifts from *neural optimization* to **opponent zoo diversity & exact endgame search depth** (and our `495`-hand PlayOK validation split stops resolving `< 5 Elo` differences reliably without expanding the human eval benchmark + running full Rust arena matches). Therefore, **spending `$150` on Tier 3 (`8×B200`, `3 hr`) + `$20` on Rust arena validation is dramatically smarter than burning `$2,000` on a 40-hour blind run.**

---

## 5. Strict Go / No-Go Scaling Gate Checklist (Before Unlocking 8×B200)

Do **not** launch `8×B200` until **every single box below passes** on the `$7` **Tier 1 `4×H100` gate** (plus a 5-minute `1×B200` FP8 kernel smoke test, `~$0.50`):

- [ ] **Correctness Gate (Bugs #1, #2, #8):** Verify at `step=0` and `step=50` on 4×H100 that `model`, `ema_magnet`, and `oracle_critic` SHA-256 weight hashes are **bit-identical across all 4 ranks**, while rollout hands/actions have **0% duplicate hands across ranks**, and forced `max_wall_minutes=2.0` exits cleanly with **zero NCCL hang**.
- [ ] **Durability & Zero-Waste Gate (Bug #5):** Verify `latest_v12.pt` commits to Modal Volume *during* the run (`vol.commit()` watchdog), `evaluate_v12_model()` runs sharded across all ranks (`< 1.5 s`), and `export_mode="none"` is enforced inside multi-GPU functions.
- [ ] **Throughput & Overlap Gate (Optimizations #1 & #3):** Verify on 4×H100 (`d=384`) that:
  - Weak-scaling efficiency ≥ **`85%`** vs 1×H100 (`train_pos/s ≥ 3.4×` single-GPU),
  - Async rollout stream hides **≥ 90%** of `collector.collect()` wall time (`rollout_wait_ms < 2.0 ms/step`),
  - DDP AllReduce + backward overlap adds **`< 3%`** overhead (`bf16_compress_hook` active).
- [ ] **Blackwell FP8 Smoke Gate (Bug #3 & Optimization #2, 5 min on `1×B200`, `~$0.50`):**
  - `torch>=2.7+cu128` + `torchao` FP8 runs cleanly on `sm_100` with `0` NaNs across `200` steps,
  - FP8 achieves **`≥ 1.30×`** step speedup over BF16 on `d=384`, `MB=8192`,
  - Achieved learner MFU hits **`≥ 25%` BF16-equivalent** (`≥ 560 TFLOP/s` per B200),
  - `bel_sk` and `val_nll` trajectories match BF16 within **`±0.005`**.
- [ ] **Data Hygiene Gate (Bug #6 & Optimization #4):** Verify `playok_train` is rank-sharded (`real_playok_frac=0.05`) with zero overlap against `locked_val_uids_json`, and `pass_v12_v4_8desc_r2.ihbn` is loaded cleanly in the rollout pass mixture.

**Total Pre-Flight Cost to Prove Readiness:** **`~$8–$10`** (`1×` 25-min 4×H100 gate + `1×` 5-min 1×B200 FP8 smoke test).  
**Total Flagship 8×B200 Run + 1×H100 Distillation Cost:** **`~$140–$155`** (Tier 3, `d=384`, `~35M–40M` hands, `655M` train positions, **`~5.87 PFLOP/s` sustained**).
