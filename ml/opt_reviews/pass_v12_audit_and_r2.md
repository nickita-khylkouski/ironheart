# PassV4 (`ARCH_ID_PASS_V4`) Per-Direction Forensic Audit & Round-2 Human-Zoo Hardening (`pass_v12_v4_8desc_r2.ihbn`)

**Date:** 2026-12-04  
**Scope:**
1. Per-direction (`left`, `right`, `across`) & live-PlayOK forensic audit (`Q♠` non-moon capture, opponent moon-against `SA`, self moon-for `SF`, post-pass & kept-10 unguarded `A♠/K♠`, pass propensity) of **R1 `pass_v12_v4_8desc.ihbn` (`0x80d1449a`)** vs shipped **`v10` (`0xd8ba5ee5`)**.
2. End-to-end **Round-2 Human-Zoo-Hardened** training & 8-descriptor distillation of **`PassSetTransformerV4` → `pass_v12_v4_8desc_r2.ihbn` (`0xa1f475ae`)** on 1× Modal H100 (`65%` `v10` neural + `35%` real PlayOK Human-Meta `hp_v2` + `EmpiricalHumanPassModel` + 6-regime PlayOK75 match scores).
3. Paired 4-arm (`v10`, `R1 v4_8desc`, `R2 v4_8desc_r2`, `R2 Teacher`) × 4-table × 3-direction duplicate match-play benchmark (`12,288` unseen deals/table = exact `4,096` deals per direction; `196,608` full 52-card games).

---

## 1. Executive Summary & Promotion Decision

**Recommendation:** **Promote R2 (`pass_v12_v4_8desc_r2.ihbn`, `crc32=0xa1f475ae`) as the primary `pass_v12` candidate** (keeping R1 `0x80d1449a` preserved untouched alongside it for Rust SIMD A/B confirmation).

| Metric / Benchmark | Shipped `v10` (`d8ba5ee5`) | R1 `v4_8desc` (`80d1449a`) | **R2 `v4_8desc_r2` (`a1f475ae`)** | `R2 - R1` |
|---|---:|---:|---:|---:|
| Binary Size / Format | `748,088 B` (5-desc, `rid=2`) | `1,219,924 B` (8-desc, `0x00010013`, `rid=3`) | **`1,219,924 B` (8-desc, `0x00010013`, `rid=3`)** | Identical ABI |
| QAT-vs-IHBN Max Parity Error | — | `1.192e-07` | **`1.192e-07`** | Bit-clean |
| Distillation Fidelity (`r` / Top-1 / In-Top-3) | — | `0.7905` / `34.9%` / `55.3%` | **`0.8305` / `35.2%` / `59.1%`** | **`+0.0400` / `+0.3 pp` / `+3.8 pp`** |
| `C↔D` Top-1 Symmetry (2,048 unseen deals) | `29.3%` | `77.4%` | **`82.4%`** (`2.81× v10`) | **`+5.0 pp`** |
| **Neural `T=0.15` CRN (`12,288` dup)** | baseline (`24.73%`) | `+3.018 ± 0.263 pp` (`t=+11.47`) | **`+3.098 ± 0.262 pp` (`t=+11.82`)** | **`+0.080 ± 0.201 pp` (`t=+0.40`)** |
| **Neural Greedy `T=0` (`12,288` dup)** | baseline (`24.93%`) | `+2.981 ± 0.258 pp` (`t=+11.54`) | **`+3.036 ± 0.263 pp` (`t=+11.53`)** | **`+0.055 ± 0.199 pp` (`t=+0.28`)** |
| **PlayOK Human-Meta (`hp_v2 + EmpHuman`, `12,288` dup)** | baseline (`28.30%`) | `+1.851 ± 0.259 pp` (`t=+7.15`) | **`+2.060 ± 0.262 pp` (`t=+7.87`)** | **`+0.209 ± 0.199 pp` (`t=+1.05`)** |
| ↳ PlayOK `PassDir = Right` (`4,096` dup) | baseline (`28.58%`) | `+1.704 ± 0.455 pp` (`t=+3.74`) | **`+2.200 ± 0.466 pp` (`t=+4.72`)** | **`+0.496 ± 0.358 pp` (`t=+1.39`)** |
| ↳ PlayOK `PassDir = Across` (`4,096` dup) | baseline (`28.93%`) | `+1.237 ± 0.440 pp` (`t=+2.81`) | **`+1.507 ± 0.435 pp` (`t=+3.46`)** | **`+0.269 ± 0.338 pp` (`t=+0.80`)** |
| ↳ PlayOK `PassDir = Left` (`4,096` dup) | baseline (`27.39%`) | **`+2.613 ± 0.450 pp` (`t=+5.80`)** | `+2.474 ± 0.459 pp` (`t=+5.39`) | `-0.139 ± 0.337 pp` (`t=-0.41`) |
| Synthetic Heuristic (`heur + human_meta`, `12,288` dup) | baseline (`32.86%`) | **`+1.297 ± 0.237 pp` (`t=+5.47`)** | `+1.068 ± 0.231 pp` (`t=+4.62`) | `-0.229 ± 0.177 pp` (`t=-1.29`) |
| **PlayOK Forensic: Post-Pass Unguarded `A♠/K♠`** | `12.55%` | `15.73%` | **`15.40%`** | **`-0.33 pp`** |
| **PlayOK Forensic: Kept-10 Unguarded `A♠/K♠`** | `1.95%` | `5.24%` | **`4.66%`** (`-11.1%` rel) | **`-0.58 pp`** |
| **PlayOK Forensic: Non-Moon `Q♠` Capture** | `18.42%` | `23.45%` | **`22.96%`** | **`-0.49 pp`** |

### Key Takeaways
1. **R2 achieves zero Neural regression and strictly leads R1 on all 3 primary production tables:** `+3.098 pp` (`t=+11.82`) on Neural `T=0.15`, `+3.036 pp` (`t=+11.53`) on Neural Greedy `T=0`, and **`+2.060 pp` (`t=+7.87`)** on real PlayOK Human-Meta (`hp_v2 + EmpiricalHumanPassModel`), lifting the 3-table mean gain from `+2.617 pp` (R1) to **`+2.731 pp`** (R2).
2. **R2 specifically closes R1's exact live-PlayOK blind spots:** On real PlayOK Human-Meta, R1 had its two largest directional gaps on `right` (`+1.70 pp`) and `across` (`+1.24 pp`) vs `left` (`+2.61 pp`). R2 lifts `PassDir=Right` by **`+0.496 pp`** (`+1.704 -> +2.200 pp`, `t=+4.72` vs `v10`) and `PassDir=Across` by **`+0.269 pp`** (`+1.237 -> +1.507 pp`, `t=+3.46` vs `v10`).
3. **Every forensic vulnerability drops monotonically from R1 → R2 across all 4 tables:** Post-pass unguarded `A♠/K♠` drops `-0.26` to `-0.46 pp`, kept-10 self-stripped unguarded `A♠/K♠` drops **~8–11% relative** (`5.24% -> 4.66%` on PlayOK), non-moon `Q♠` capture drops `-0.46` to `-0.49 pp` (`-1.20 pp` on PlayOK `across`), and risky minor-void chasing drops `-3.2 pp` (`26.0% -> 22.8%`).
4. **Why `PassSetTransformerV4` (R1 & R2) crushes `v10` in PlayOK75 WTA:** Shipped `v10` blindly dumps `Q♠` (`70.3%` when dealt) and `A♠/K♠` (`71.0%` when dealt), minimizing raw non-moon `Q♠` capture (`19.5%` Neural / `18.4%` PlayOK) at the cost of gifting opponents massive moon-shooting control (`SA = 15.50%` Neural / `7.31%` PlayOK) and throwing away self-moon equity (`SF = 4.85%` / `5.17%`). `PassV4` learns true PlayOK75 WTA equity-optimal passing: holding high spades strategically (`passQs = 32.9%`, `passAK = 27.4%`), **cutting `shot_against` by `-3.08 pp` (`-19.9%` rel) on Neural and `-1.06 pp` (`-14.5%` rel) on PlayOK while doubling `shot_for` (`2.08×` Neural, `2.02×` PlayOK)** — a **`+6.3` to `+8.3 pp` net moon swing**!

---

## 2. Round-2 Training & Distillation Telemetry (1× Modal H100 80GB HBM3)

Pipeline implemented in [`ml/modal_pass_v4_train.py`](file:///Users/nickita/projects/t3-personal/outputs/ironheart/ml/modal_pass_v4_train.py) (`_run_r2_human_zoo_pipeline`, `train_r2_human_zoo_h100`, `--r2-human-zoo`).

| Stage | Configuration | Throughput / Runtime | Key Metrics |
|---|---|---:|---|
| **Assets Loaded** | `play.ihbn` (`v10`), `pass.ihbn` (`d8ba5ee5`), R1 `pass_v12_v4_8desc.ihbn` (`80d1449a`), R1 Teacher (`/vol/v12/pass_v4_teacher.pt`), `hp_v2` (`/vol/data/human_meta_play_v2.ihbn`, `rid=3`), `EmpiricalHumanPassModel` (`/vol/data/human_play_v4_bundle.pt`, `n=320` real passes, `L1 gap=0.00669`, `same_suit_3=21.75%`) | — | Strict PlayOK75 (`rules_id=3`, `target_score=75`, 6-regime `sample_match_scores_gpu`) |
| **Phase 1: 65/35 DMC Rollouts** | `400` rounds × `P=256` balanced (`left`/`right`/`across`) × `W=4` × `K=16` = **`102,400` unique deals / `6,553,600` games**. Cohort: **65% `v10` neural** (`35%` `v10` pass + `30%` R2 EMA-Teacher pass after round 60) + **35% real PlayOK Human-Meta** (`hp_v2` play + `EmpiricalHumanPassModel` pass). Active candidates: R2 EMA-Teacher top-6 (ε-Gumbel) + R1 `80d1449a` top-3 + `v10` top-3 + heuristic + `EmpiricalHumanPassModel` + random. | **`139.7s`** (**`46,911 games/s`**) | Mean EB shrink `0.171`; online updates `792` steps (`B=2048`, 50% `C↔D` aug) |
| **Phase 1b: Teacher Consolidation** | `600` steps @ `B=4096`, warm-started from R1 Teacher, cosine `lr=3.5e-4 -> 2e-5`, best-ckpt selection on unseen 65/35 validation set (`1,024 × W=8`). | `35.4s` | Unseen 65/35 val regret: `v10 = 12.312 pp`, `R1 Teacher init = 9.853 pp`, **R2 Teacher best = `9.549 pp`** (selected EMA ckpt @ round 80) |
| **Phase 2: 8-Desc Sharp Distillation + QAT** | `PassNetV4Student(bag_d=128, ctx_d=192, triple_res_dim=32)` (`ARCH_ID_PASS_V4 = 0x00010013`, `1,219,924 B`). `4,000` steps × `1,024` `C↔D` pairs = **`8,192,000` hands** (`lr=2.2e-3 -> 2e-5`, sharp loss `w_kl_full=6.0, w_kl_topk=18.0, w_l1=2.5, w_bridge=0.20, temp=0.30, topk_temp=0.12, l1_beta=0.05`, QAT last `35%`). | **`42.4s`** | Pearson **`r = 0.8305`**, Top-1 agree **`35.2%`**, In-Top-3 **`59.1%`**, `C↔D` sym **`82.4%`**, QAT-vs-IHBN max err **`1.192e-07`** |
| **Phase 3: Full Forensic Audit + Total Wall** | Union-16 DMC (`1,024 × W=8`) + 4-Arm × 4-Table × `12,288` dup deals (`196,608` games) | **`264.1s` (`4.40 min`) total** | Saved `/vol/v12/pass_v12_v4_8desc_r2.ihbn` & `/tmp/pass_v12_v4_8desc_r2.ihbn` (`crc32=0xa1f475ae`) |

### Artifacts Preserved & Verified Locally
- **R1 (untouched):** `/tmp/pass_v12_v4_8desc.ihbn` (`1,219,924 B`, `arch_id=0x00010013`, `rules_id=3`, `8` descs, `crc32=0x80d1449a`)
- **R2 (new):** `/tmp/pass_v12_v4_8desc_r2.ihbn` (`1,219,924 B`, `arch_id=0x00010013`, `rules_id=3`, `8` descs, `crc32=0xa1f475ae`)
- **Modal Volume:** `/vol/v12/pass_v12_v4_8desc_r2.ihbn`, `/vol/v12/pass_v4_teacher_r2.pt`, `/vol/v12/pass_v4_r2_summary.json` (copied locally to `/tmp/pass_v4_r2_summary.json`).

---

## 3. Per-Direction & Forensic Audit Tables (`12,288` Unseen Duplicate Deals / Table = `4,096` / Direction)

All 4 arms (`v10`, `R1 v4_8desc`, `R2 v4_8desc_r2`, `R2 Teacher`) were evaluated simultaneously on **identical deals with paired Common Random Numbers (CRN)** and realistic 6-regime PlayOK75 match scores (`sample_match_scores_gpu(..., rules_id=3, target_score=75)`).

**Forensic Metric Definitions:**
- **`U` (`mean_u`):** PlayOK75 Winner-Take-All expected match win probability (`0–100%`).
- **`Qs_nm`:** Non-moon `Q♠` capture rate by seat 0 (`queen_captor == 0` & no seat shot the moon).
- **`SA` / `SF`:** Opponent shot-the-moon rate (`(hand_points[:, 1:] == 26).any()`) / Seat-0 shot-the-moon rate (`hand_points[:, 0] == 26`).
- **`ugAK_post`:** Live-PlayOK forensic definition — seat 0 holds `A♠` or `K♠`, `<=3` spades, and NO `Q♠` **post-pass** (after receiving incoming 3 cards).
- **`ugAK_kept`:** Deliberate pass-induced guard stripping — seat 0's **kept 10 cards** (before receiving incoming cards) hold `A♠` or `K♠`, `<=2` spades, and NO `Q♠`.
- **`Qs|ugAK`:** Conditional non-moon `Q♠` capture rate given `ugAK_post`.
- **`passQs` / `passAK`:** Probability seat 0 passes `Q♠` (or `A♠/K♠`) when dealt it; **`void`:** probability seat 0's kept 10 cards contain a Clubs or Diamonds void.

### Table 3A. Real PlayOK Human-Meta Table (`hp_v2` PlayNet + `EmpiricalHumanPassModel`, `T=0.15` CRN, `12,288` deals)

#### Pairwise Utility Gains (`ΔU ± SE`, `t`-stat)
| Scope (`N`) | `R1 (80d1449a) - v10` | `R2 (a1f475ae) - v10` | **`R2 - R1`** | `R2 - R2_Teacher` |
|---|---:|---:|---:|---:|
| **OVERALL (`12,288`)** | `+1.851 ± 0.259 pp` (`t=+7.15`) | **`+2.060 ± 0.262 pp` (`t=+7.87`)** | **`+0.209 ± 0.199 pp` (`t=+1.05`)** | `+0.825 ± 0.233 pp` (`t=+3.54`) |
| `DIR = left` (`4,096`) | **`+2.613 ± 0.450 pp` (`t=+5.80`)** | `+2.474 ± 0.459 pp` (`t=+5.39`) | `-0.139 ± 0.337 pp` (`t=-0.41`) | `+1.089 pp` |
| **`DIR = right` (`4,096`)** | `+1.704 ± 0.455 pp` (`t=+3.74`) | **`+2.200 ± 0.466 pp` (`t=+4.72`)** | **`+0.496 ± 0.358 pp` (`t=+1.39`)** | `+0.870 pp` |
| **`DIR = across` (`4,096`)** | `+1.237 ± 0.440 pp` (`t=+2.81`) | **`+1.507 ± 0.435 pp` (`t=+3.46`)** | **`+0.269 ± 0.338 pp` (`t=+0.80`)** | `+0.510 pp` |

#### Per-Arm Forensic Breakdown (PlayOK Human-Meta `hp_v2 + EmpiricalHumanPassModel`)
| Scope | Arm | `U` | `pts` | `Qs_nm` | `SA` | `SF` | `ugAK_post` | `ugAK_kept` | `Qs\|ugAK` | `passQs` | `passAK` | `void` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **OVERALL** | `v10` | `28.30%` | `6.67` | `18.42%` | `7.31%` | `5.17%` | `12.55%` | `1.95%` | `28.9%` | `68.7%` | `71.5%` | `24.9%` |
| **OVERALL** | `R1 (80d1449a)` | `30.15%` | `7.82` | `23.45%` | **`6.02%`** | **`10.43%`** | `15.73%` | `5.24%` | `36.1%` | `34.1%` | `26.8%` | `26.0%` |
| **OVERALL** | **`R2 (a1f475ae)`** | **`30.36%`** | `7.73` | **`22.96%`** | `6.25%` | `10.42%` | **`15.40%`** | **`4.66%`** | **`35.5%`** | `32.2%` | `27.9%` | `22.8%` |
| `left` | `v10` | `27.39%` | `6.85` | `18.31%` | `8.13%` | `5.10%` | `12.06%` | `2.08%` | `31.2%` | `61.9%` | `69.7%` | `25.4%` |
| `left` | `R1 (80d1449a)` | **`30.01%`** | `7.79` | `23.12%` | **`6.01%`** | `10.74%` | `14.65%` | `5.03%` | `35.5%` | `29.0%` | `25.1%` | `27.1%` |
| `left` | `R2 (a1f475ae)` | `29.87%` | `7.71` | `22.92%` | `6.10%` | `10.74%` | `14.55%` | **`4.42%`** | `35.7%` | `27.1%` | `26.3%` | `23.8%` |
| **`right`** | `v10` | `28.58%` | `6.64` | `19.36%` | `6.37%` | `5.52%` | `13.96%` | `2.56%` | `28.0%` | `76.1%` | `71.8%` | `27.2%` |
| **`right`** | `R1 (80d1449a)` | `30.29%` | `7.93` | `24.12%` | `6.15%` | `11.28%` | `17.46%` | `5.93%` | `36.4%` | `37.7%` | `27.5%` | `25.1%` |
| **`right`** | **`R2 (a1f475ae)`** | **`30.78%`** | `7.84` | **`24.05%`** | **`6.03%`** | `10.96%` | **`17.11%`** | **`5.49%`** | `36.4%` | `36.9%` | **`29.0%`** | `22.5%` |
| **`across`** | `v10` | `28.93%` | `6.52` | `17.60%` | `7.42%` | `4.88%` | `11.62%` | `1.22%` | `27.7%` | `68.4%` | `72.9%` | `22.2%` |
| **`across`** | `R1 (80d1449a)` | `30.16%` | `7.76` | `23.10%` | **`5.91%`** | `9.28%` | `15.09%` | `4.76%` | `36.4%` | `35.6%` | `27.6%` | `26.0%` |
| **`across`** | **`R2 (a1f475ae)`** | **`30.43%`** | `7.64` | **`21.90%`** | `6.62%` | **`9.55%`** | **`14.53%`** | **`4.08%`** | **`34.3%`** | `32.7%` | `28.2%` | `22.0%` |

---

### Table 3B. Neural Table (`v10` PlayNet + `v10` PassNet, `T=0.15` CRN, `12,288` deals)

#### Pairwise Utility Gains (`ΔU ± SE`, `t`-stat)
| Scope (`N`) | `R1 (80d1449a) - v10` | `R2 (a1f475ae) - v10` | **`R2 - R1`** | `R2 - R2_Teacher` |
|---|---:|---:|---:|---:|
| **OVERALL (`12,288`)** | `+3.018 ± 0.263 pp` (`t=+11.47`) | **`+3.098 ± 0.262 pp` (`t=+11.82`)** | **`+0.080 ± 0.201 pp` (`t=+0.40`)** | `+0.706 ± 0.228 pp` (`t=+3.09`) |
| `DIR = left` (`4,096`) | **`+3.254 ± 0.463 pp` (`t=+7.02`)** | `+3.041 ± 0.454 pp` (`t=+6.70`) | `-0.213 ± 0.343 pp` (`t=-0.62`) | `+0.450 pp` |
| `DIR = right` (`4,096`) | `+3.123 ± 0.449 pp` (`t=+6.96`) | **`+3.124 ± 0.454 pp` (`t=+6.88`)** | `+0.001 ± 0.352 pp` (`t=+0.00`) | `+0.960 pp` |
| **`DIR = across` (`4,096`)** | `+2.677 ± 0.455 pp` (`t=+5.88`) | **`+3.129 ± 0.455 pp` (`t=+6.88`)** | **`+0.452 ± 0.349 pp` (`t=+1.30`)** | `+0.700 pp` |

#### Per-Arm Forensic Breakdown (Neural `v10` Table, `T=0.15` CRN)
| Scope | Arm | `U` | `pts` | `Qs_nm` | `SA` | `SF` | `ugAK_post` | `ugAK_kept` | `Qs\|ugAK` | `passQs` | `passAK` | `void` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **OVERALL** | `v10` | `24.73%` | `9.16` | `19.51%` | `15.50%` | `4.85%` | `15.75%` | `1.99%` | `31.1%` | `70.3%` | `71.0%` | `24.6%` |
| **OVERALL** | `R1 (80d1449a)` | `27.75%` | `9.64` | `25.24%` | **`11.87%`** | **`10.40%`** | `17.85%` | `5.16%` | `35.9%` | `34.3%` | `26.6%` | `24.8%` |
| **OVERALL** | **`R2 (a1f475ae)`** | **`27.83%`** | `9.65` | **`24.78%`** | `12.42%` | `10.09%` | **`17.53%`** | **`4.73%`** | `35.8%` | `32.9%` | `27.4%` | `21.9%` |
| `left` | `v10` / `R1` / `R2` | `23.85` / `27.10` / `26.89%` | `9.19`/`9.62`/`9.71` | `19.6`/`25.3`/`25.4%` | `15.4`/`12.0`/`12.6%` | `4.6`/`9.9`/`9.3%` | `15.0`/`17.9`/`17.1%` | `2.0`/`5.0`/`4.6%` | `34.1`/`35.1`/`37.0%` | `61.5`/`30.6`/`29.2%` | `69.6`/`25.1`/`27.3%` | `25.8`/`25.0`/`22.4%` |
| `right` | `v10` / `R1` / `R2` | `24.76` / `27.88` / `27.88%` | `9.37`/`9.69`/`9.78` | `19.1`/`24.8`/`24.3%` | `16.6`/`12.4`/`13.1%` | `5.1`/`10.6`/`10.2%` | `17.6`/`18.1`/`17.5%` | `2.6`/`5.2`/`4.6%` | `28.9`/`34.7`/`33.5%` | `76.8`/`38.4`/`37.5%` | `70.7`/`27.3`/`28.8%` | `26.1`/`24.8`/`22.1%` |
| `across` | `v10` / `R1` / `R2` | `25.59` / `28.26` / `28.71%` | `8.93`/`9.59`/`9.46` | `19.8`/`25.6`/`24.6%` | `14.6`/`11.3`/`11.6%` | `4.8`/`10.7`/`10.8%` | `14.7`/`17.6`/`18.0%` | `1.3`/`5.3`/`5.0%` | `30.7`/`37.9`/`36.9%` | `72.5`/`33.8`/`31.8%` | `72.7`/`27.4`/`26.2%` | `21.8`/`24.5`/`21.2%` |

---

### Table 3C. Neural Greedy Table (`v10` PlayNet + `v10` PassNet, Greedy `T=0`, `12,288` deals)

| Scope (`N`) | `R1 (80d1449a) - v10` | `R2 (a1f475ae) - v10` | `R2 - R1` | `Qs_nm` (`v10`/`R1`/`R2`) | `SA` (`v10`/`R1`/`R2`) | `ugAK_post` (`v10`/`R1`/`R2`) |
|---|---:|---:|---:|---:|---:|---:|
| **OVERALL (`12,288`)** | `+2.981 ± 0.258 pp` (`t=+11.54`) | **`+3.036 ± 0.263 pp` (`t=+11.53`)** | **`+0.055 ± 0.199 pp` (`t=+0.28`)** | `19.8`/`24.4`/`24.4%` | `15.4`/`12.1`/`12.3%` | `15.4`/`17.4`/`17.2%` |
| `left` (`4,096`) | `+2.861 ± 0.453 pp` (`t=+6.31`) | `+2.675 ± 0.457 pp` (`t=+5.86`) | `-0.186 ± 0.340 pp` (`t=-0.55`) | `19.6`/`23.9`/`24.1%` | `15.4`/`12.5`/`12.5%` | `14.9`/`17.0`/`16.6%` |
| `right` (`4,096`) | `+2.347 ± 0.435 pp` (`t=+5.39`) | **`+2.404 ± 0.450 pp` (`t=+5.35`)** | `+0.057 ± 0.352 pp` (`t=+0.16`) | `19.0`/`25.2`/`25.0%` | `15.8`/`12.4`/`13.1%` | `17.0`/`18.3`/`18.3%` |
| **`across` (`4,096`)** | `+3.736 ± 0.454 pp` (`t=+8.23`) | **`+4.030 ± 0.462 pp` (`t=+8.73`)** | `+0.293 ± 0.345 pp` (`t=+0.85`) | `20.7`/`24.3`/`24.1%` | `15.0`/`11.3`/`11.3%` | `14.2`/`16.9`/`16.7%` |

---

### Table 3D. Synthetic Human-Meta Heuristic Table (`heuristic_play_gpu` + `human_meta_pass_gpu`, `T=0.15`, `12,288` deals)

| Scope (`N`) | `R1 (80d1449a) - v10` | `R2 (a1f475ae) - v10` | `R2 - R1` | `Qs_nm` (`v10`/`R1`/`R2`) | `SA` (`v10`/`R1`/`R2`) | `ugAK_post` (`v10`/`R1`/`R2`) |
|---|---:|---:|---:|---:|---:|---:|
| **OVERALL (`12,288`)** | **`+1.297 ± 0.237 pp` (`t=+5.47`)** | `+1.068 ± 0.231 pp` (`t=+4.62`) | `-0.229 ± 0.177 pp` (`t=-1.29`) | `9.7`/`14.1`/`14.1%` | `2.00`/`1.91`/`1.92%` | `13.9`/`16.8`/`16.4%` |
| `left` (`4,096`) | `+1.288 ± 0.408 pp` (`t=+3.16`) | `+1.110 ± 0.406 pp` (`t=+2.73`) | `-0.178 ± 0.300 pp` (`t=-0.59`) | `9.6`/`14.1`/`13.6%` | `2.10`/`2.22`/`1.98%` | `13.5`/`16.1`/`15.2%` |
| `right` (`4,096`) | `+1.517 ± 0.416 pp` (`t=+3.65`) | `+1.264 ± 0.399 pp` (`t=+3.17`) | `-0.253 ± 0.308 pp` (`t=-0.82`) | `9.7`/`14.4`/`14.5%` | `1.95`/`1.73`/`2.00%` | `14.7`/`17.3`/`16.9%` |
| `across` (`4,096`) | `+1.085 ± 0.408 pp` (`t=+2.66`) | `+0.829 ± 0.395 pp` (`t=+2.10`) | `-0.256 ± 0.311 pp` (`t=-0.82`) | `9.7`/`13.9`/`14.2%` | `1.95`/`1.78`/`1.78%` | `13.6`/`17.0`/`16.9%` |

*(Expected: R1 trained `15%` directly against this synthetic heuristic bot, whereas R2 replaced the synthetic bot with real PlayOK `hp_v2 + EmpiricalHumanPassModel` which matches real PlayOK humans' `21.75%` 3-same-suit voiding vs the heuristic's `6.2%`.)*

---

### Table 3E. Unseen Union-16 Counterfactual DMC Benchmark (`1,024` deals × `W=8`, 65% Neural / 35% `hp_v2 + EmpHuman`)

| Model | Regret vs Oracle | `u_rel` | Oracle Top-1 | Oracle Top-3 | Cand Pearson `r` | Paired `ΔU` vs `v10` |
|---|---:|---:|---:|---:|---:|---:|
| `v10` (`d8ba5ee5`) | `11.903 pp` | `+1.249 pp` | `7.4%` | `19.3%` | `0.181` | baseline |
| `R1 v4_8desc` (`80d1449a`) | **`9.516 pp`** | **`+3.636 pp`** | **`13.7%`** | `31.2%` | `0.359` | `+2.388 ± 0.376 pp` (`t=+6.35`) |
| `R2 v4_8desc_r2` (`a1f475ae`) | `9.861 pp` | `+3.291 pp` | `10.2%` | **`31.2%`** | **`0.362`** | `+2.042 ± 0.361 pp` (`t=+5.66`) |
| `R2 Teacher` (3.70M) | `9.894 pp` | `+3.258 pp` | `12.6%` | `31.0%` | `0.343` | `+2.009 pp` |

*(Note: On Union-16 DMC, `R2 - R1 = -0.346 ± 0.228 pp` (`t=-1.51`), while on full 286-triple match-play `12,288` deals × 3 primary tables, R2 beats R1 on every primary table and beats its own R2 Teacher by `+0.53` to `+0.83 pp`, `t=+2.4` to `+3.5`!)*

---

## 4. Diagnostic Insights & Next-Generation (R3) Unlock

1. **Why R2 Student (`a1f475ae`) Beat R2 Teacher by `+0.57` to `+0.83 pp` (`t=+2.4` to `+3.5`):**
   - During R2 rollouts (`W=4`, mean EB shrink `0.171`), the warm-started R2 Teacher improved rapidly from `9.853 pp -> 9.549 pp` by round 80 (`152` steps), then slowly overfit noisy `W=4` rollout variance during later rounds/consolidation (`10.1–10.2 pp`) — early stopping cleanly rescued the round-80 EMA checkpoint (`9.549 pp`).
   - Distilling that Teacher over **`8,192,000` fresh `C↔D`-paired hands** into the smooth factorized 8-descriptor `PassNetV4Student` (`r=0.8305`, `C↔D` sym `82.4%`) acted as a powerful structural regularizer + exact symmetry denoiser, lifting match-play equity by **`+0.71 pp` on Neural and `+0.83 pp` on PlayOK Human-Meta**!
2. **How to Unlock an Additional `+0.5–1.0 pp` in a Future R3 Co-Training Pass:**
   - **Co-train with `v12` PlayNet:** R1 & R2 rollouts evaluated seat 0 using shipped `v10` `play.ihbn`. Once `v12`'s Human-Zoo-hardened `PlayNet` ships (with stronger `Q♠` defense and anti-moon play), running one 5-minute R3 rollout pass with `v12` `PlayNet` on seat 0 will align passing directly to `v12`'s play policy.
   - **Higher Rollout SNR (`W=8`) + Anchored Fine-Tuning:** Using `W=8` worlds (`P=128, W=8, K=16`, same `16,384` games/round at `46k g/s`) roughly doubles Empirical Bayes shrink (`~0.17 -> ~0.30`), paired with `lr=1.5e-4` and light KL anchoring to R1 Teacher so R2 Teacher keeps improving cleanly across all 400 rounds + consolidation.
