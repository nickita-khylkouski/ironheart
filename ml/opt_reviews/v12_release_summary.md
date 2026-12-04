# IronHeart v12 Release Verification Summary (`PASS`)

- **Timestamp (UTC)**: `2026-12-04T10:43:24Z` | **Git**: `main@48c068cee425` (dirty=True)
- **Total Wall Time**: `41.82s` (CPU-only, zero GPU dependency)

## 1. Unit Test Suites

| Suite | Status | Cases | Time | Summary |
|---|---|---:|---:|---|
| `ml/test_pass_v4.py` | **PASS** | 7 | 1.33s | All 7 tests passed in 0.57s |
| `ml/test_arch_v4.py` | **PASS** | 23 | 1.53s | All 23 tests passed in 1.07s |
| `scripts/test_playok_bridge.mjs` | **PASS** | 43 | 0.09s | All 43 PlayOK simulation tests passed |

## 2. `.ihbn` Binary Integrity Verification

Verified **20/20** `.ihbn` binaries (magic, version, kind/arch/descs, file_len, IEEE CRC-32, 16B align, zero pad, finite positive scales & finite biases):

| Artifact | Layout | Kind | Arch | Rules | Descs | Size | CRC-32 | SHA-256 (12) | Status |
|---|---|---|---|---:|---:|---:|---|---|---|
| `models/belief.ihbn` | BeliefV3_4desc | `belief` | `0x00010001` | 3 | 4 | 951.9 KB (974,720 B) | `0xe52f1514` | `095512c4e211` | **PASS** |
| `models/pass.ihbn` | PassV4Student_8desc | `pass` | `0x00010013` | 3 | 8 | 1.16 MB (1,219,924 B) | `0x484fac50` | `32afb8fa75fa` | **PASS** |
| `models/play.ihbn` | PlayV3_6desc | `play` | `0x00010004` | 3 | 6 | 3.59 MB (3,762,816 B) | `0x834b5c68` | `10ea2dd34827` | **PASS** |
| `models/teacher_v4.ihbn` | PlayV4Transformer_LayoutB_107desc | `play_transformer` | `0x00010006` | 3 | 107 | 6.62 MB (6,941,036 B) | `0x5a8de030` | `45adb7d0a356` | **PASS** |
| `extension/models/belief.ihbn` | BeliefV3_4desc | `belief` | `0x00010001` | 3 | 4 | 951.9 KB (974,720 B) | `0xe52f1514` | `095512c4e211` | **PASS** |
| `extension/models/pass.ihbn` | PassCompat_5desc | `pass` | `0x00010003` | 3 | 5 | 730.6 KB (748,088 B) | `0x07a951af` | `66cc1f2c830e` | **PASS** |
| `extension/models/play.ihbn` | PlayV3_6desc | `play` | `0x00010004` | 3 | 6 | 3.59 MB (3,762,816 B) | `0x834b5c68` | `10ea2dd34827` | **PASS** |
| `ml/checkpoints/v12_full_v4c_d384/belief.ihbn` | BeliefV3_4desc | `belief` | `0x00010001` | 3 | 4 | 951.9 KB (974,720 B) | `0xe52f1514` | `095512c4e211` | **PASS** |
| `ml/checkpoints/v12_full_v4c_d384/play.ihbn` | PlayV3_6desc | `play` | `0x00010004` | 3 | 6 | 3.59 MB (3,762,816 B) | `0x834b5c68` | `10ea2dd34827` | **PASS** |
| `ml/checkpoints/v12_full_v4c_d384/play_v4.ihbn` | PlayV4Student_LayoutA_11desc | `play` | `0x00010005` | 3 | 11 | 3.82 MB (4,009,760 B) | `0x0e1a0434` | `346dfec65c62` | **PASS** |
| `ml/checkpoints/v12_full_v4c_d384/teacher_v4.ihbn` | PlayV4Transformer_LayoutB_107desc | `play_transformer` | `0x00010006` | 3 | 107 | 6.62 MB (6,941,036 B) | `0x5a8de030` | `45adb7d0a356` | **PASS** |
| `ml/checkpoints/v12_full_v4a/belief.ihbn` | BeliefV3_4desc | `belief` | `0x00010001` | 3 | 4 | 951.9 KB (974,720 B) | `0x6dfe1fb2` | `6a4206da6b68` | **PASS** |
| `ml/checkpoints/v12_full_v4a/play.ihbn` | PlayV3_6desc | `play` | `0x00010004` | 3 | 6 | 3.59 MB (3,762,816 B) | `0xdc5c3453` | `c3ec22db4676` | **PASS** |
| `ml/checkpoints/v12_full_v4a/play_v4.ihbn` | PlayV4Student_LayoutA_11desc | `play` | `0x00010005` | 3 | 11 | 3.82 MB (4,009,760 B) | `0xe936967e` | `53f0cd9db18e` | **PASS** |
| `ml/checkpoints/v12_full_v4a/teacher_v4.ihbn` | PlayV4Transformer_LayoutB_107desc | `play_transformer` | `0x00010006` | 3 | 107 | 6.62 MB (6,941,036 B) | `0x6642efc7` | `e677f528e1ca` | **PASS** |
| `ml/checkpoints/v12_pass/pass_v12_compat.ihbn` | PassCompat_5desc | `pass` | `0x00010003` | 3 | 5 | 730.6 KB (748,088 B) | `0x07a951af` | `66cc1f2c830e` | **PASS** |
| `ml/checkpoints/v12_pass/pass_v12_v4_8desc.ihbn` | PassV4Student_8desc | `pass` | `0x00010013` | 3 | 8 | 1.16 MB (1,219,924 B) | `0x484fac50` | `32afb8fa75fa` | **PASS** |
| `ml/checkpoints/v12_pass/pass_v12_v4_8desc_r2.ihbn` | PassV4Student_8desc | `pass` | `0x00010013` | 3 | 8 | 1.16 MB (1,219,924 B) | `0xe91a441f` | `31dd8931ba17` | **PASS** |
| `ml/checkpoints/v12_human_play/human_meta_play.ihbn` | PlayV3_6desc | `play` | `0x00010004` | 3 | 6 | 3.59 MB (3,762,816 B) | `0x628e16d3` | `2f80c025d4e3` | **PASS** |
| `ml/checkpoints/v12_human_play_v3/human_meta_play.ihbn` | PlayV3_6desc | `play` | `0x00010004` | 3 | 6 | 3.59 MB (3,762,816 B) | `0x329b86c7` | `bccf494d280a` | **PASS** |

### 2b. Promoted Models Parity & Provenance (`models/` & `extension/models/`)

Promotion checks: **11/11 PASS**

| Promoted Artifact | Layout | SHA-256 (12) | Source Checkpoint Match |
|---|---|---|---|
| `models/belief.ihbn` | BeliefV3_4desc | `095512c4e211` | `ml/checkpoints/v12_full_v4c_d384/belief.ihbn` |
| `models/play.ihbn` | PlayV3_6desc | `10ea2dd34827` | `ml/checkpoints/v12_full_v4c_d384/play.ihbn` |
| `models/pass.ihbn` | PassV4Student_8desc | `32afb8fa75fa` | `ml/checkpoints/v12_pass/pass_v12_v4_8desc.ihbn` |
| `models/teacher_v4.ihbn` | PlayV4Transformer_LayoutB_107desc | `45adb7d0a356` | `ml/checkpoints/v12_full_v4c_d384/teacher_v4.ihbn` |
| `extension/models/belief.ihbn` | BeliefV3_4desc | `095512c4e211` | `ml/checkpoints/v12_full_v4c_d384/belief.ihbn` |
| `extension/models/play.ihbn` | PlayV3_6desc | `10ea2dd34827` | `ml/checkpoints/v12_full_v4c_d384/play.ihbn` |
| `extension/models/pass.ihbn` | PassCompat_5desc | `66cc1f2c830e` | `ml/checkpoints/v12_pass/pass_v12_compat.ihbn` |

## 3. Zero-Leakage PlayOK Wild Benchmark (Promoted v12 & Candidates)

- **Zero-Leakage Assertion**: `train_val_overlap = 0` (checked `114/114` locked val hands against `534` train UIDs, `sha256_12=db3945caf2f1`, extra unseen >=1700 Elo hands: `60`)

### 3a. Belief & Human Play (Locked Val `114` Hands)

| Model | Belief CE (DP) | Δ vs Promoted | Q♠ Brier | Void Acc | Play Top-1 | Δ vs Promoted | Play Top-3 | Play NLL | Δ NLL |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `promoted_v12_core` | 0.8299 | base | 0.3705 | 83.57% | 48.33% | base | 88.14% | 1.2005 | base |
| `promoted_v12_teacher_v4` | 0.8115 | -0.0184 | 0.3774 | 84.68% | 47.15% | -1.19pp | 87.06% | 1.2078 | +0.0073 |
| `promoted_extension` | 0.8299 | +0.0000 | 0.3705 | 83.57% | 48.33% | +0.00pp | 88.14% | 1.2005 | +0.0000 |
| `v12_v4c_d384_play_v4` | 0.8555 | +0.0255 | 0.4055 | 81.97% | 48.39% | +0.06pp | 87.74% | 1.1929 | -0.0075 |
| `v12_v4c_d384_best_pt` | 0.8106 | -0.0193 | 0.3579 | 85.48% | 45.85% | -2.49pp | 85.65% | 1.2581 | +0.0576 |
| `v12_v4a_v3_dropin` | 0.8324 | +0.0025 | 0.3713 | 83.44% | 47.88% | -0.45pp | 88.42% | 1.2006 | +0.0001 |
| `v12_v4a_play_v4` | 0.8539 | +0.0240 | 0.3822 | 82.13% | 47.66% | -0.68pp | 87.74% | 1.1997 | -0.0008 |
| `v12_v4a_teacher_v4` | 0.8477 | +0.0178 | 0.4475 | 82.70% | 40.37% | -7.97pp | 83.22% | 1.3452 | +0.1447 |
| `v12_v4a_best_pt` | 0.8477 | +0.0178 | 0.4473 | 82.73% | 40.51% | -7.83pp | 83.25% | 1.3447 | +0.1442 |
| `v12_human_play_v2` | - | - | - | - | 62.57% | +14.24pp | 91.89% | 0.9910 | -0.2095 |
| `v12_human_play_v3` | - | - | - | - | 62.43% | +14.10pp | 92.29% | 0.9858 | -0.2147 |

### 3b. PassNet Candidates (vs Locked-Val Real Humans & Live `gm-ultra`)

| Model | Exact 3/3 vs gm-u | Overlap/3 | L1 Gap vs Humans | Q♠% | A♠/K♠% | Right Strip A♠/K♠ (<=2 low♠) |
|---|---:|---:|---:|---:|---:|---:|
| `promoted_v12_core` | 22.22% | 1.81 | 0.0747 | 8.35% | 11.42% | 44.09% |
| `promoted_extension` | 23.81% | 1.71 | 0.0681 | 9.62% | 12.35% | 48.39% |
| `v12_pass_compat` | 23.81% | 1.71 | 0.0681 | 9.62% | 12.35% | 48.39% |
| `v12_pass_v4_8desc` | 22.22% | 1.81 | 0.0747 | 8.35% | 11.42% | 44.09% |
| `v12_pass_v4_8desc_r2` | 28.57% | 1.87 | 0.0762 | 7.90% | 11.31% | 43.01% |

