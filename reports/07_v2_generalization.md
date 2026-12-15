# Report 07: Multi-Domain Generalization, `ORG` Hardening, and XLM-R + CRF (v2)

Pre-registration: [`reports/07_v2_generalization_prereg.md`](07_v2_generalization_prereg.md).
Code: `src/crf.py`, `src/text.py`, `src/augment.py`, `src/dates.py`, `src/infer.py`, `src/train.py`, `src/predict.py`, `scripts/build_generalization_bench.py`.
Frozen test sets: `data/resplit/test_gold.conll` (`1,677` sentences / `1,428` groups), `data/benchmarks/generalization_test.jsonl` (`100` author-written sentences across 4 slices), `az_negatives_test.jsonl` (`245` entity-free sentences).

---

## 1. Executive Summary & Validation Decision

**Arm D** (`xlm-roberta-base + CRF`) and **Arm E** (`xlm-roberta-large + CRF`) were trained with the v2 recipe across 3 fixed seeds (`42, 43, 44`).

- **Winning arm (validation only):** **Arm E (`xlm-roberta-large + CRF`)** cleared both safety gates (`neg_val_fp = 0.0095 <= 0.03`, `resplit_val_f1 = 0.9191 >= 0.9008`) and achieved the highest 3-seed `val_composite`: **`0.8670 ± 0.0043`** vs Arm D `0.8462 ± 0.0083` and v1 `C+neg` `0.7778 ± 0.0148`.
- **Locked packaged models (weights not redistributed in git):**
  - `models/final/az-ner-xlmr/` (primary): Arm E **`seed=44`** (`kaggle-v2-armE-large-crf-s44`, `val_composite = 0.8720`, `2.1 GB`, MLflow run `cc36f09d528a4e96818255a555b652e9`).
  - `models/final/az-ner-xlmr-base-v2/` (fast companion): Arm D **`seed=44`** (`kaggle-v2-armD-base-crf-s44`, `val_composite = 0.8548`, `1.1 GB`, MLflow run `0bdd6073a09e4d1982a4cf8cb1c290fd`).
  - `models/final/az-ner-xlmr-v1/` (preserved v1 reference): `kaggle-resplit-armCneg-s44` (`val_composite = 0.7869`, `1.1 GB`, MLflow run `f03e226fe82244e3a6a3711e04e82286`).

---

## 2. Validation-Only Selection

### 2.1 Three-seed validation summary (`mean ± std`)

| Arm | Backbone + Head | `resplit_val_f1` | `val_ORG_f1` | `val_lc_f1` | `val_up_f1` | `gen_val_f1` | `neg_val_fp` | `val_hard_empty_fp` | `val_composite` | Gate status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| v1 `C+neg` | `xlm-r-base` + `softmax` | `0.9092 ± 0.0033` | `0.7434 ± 0.0055` | `0.5163 ± 0.0705` | `0.4627 ± 0.0537` | `0.7127 ± 0.0179` | `0.0163 ± 0.0071` | `0.1979 ± 0.0180` | `0.7778 ± 0.0148` | Reference |
| Arm D | `xlm-r-base` + `CRF` (v2) | `0.9109 ± 0.0020` | `0.7488 ± 0.0242` | `0.8822 ± 0.0165` | `0.7648 ± 0.0369` | `0.7710 ± 0.0569` | `0.0204 ± 0.0108` | `0.2222 ± 0.0694` | `0.8462 ± 0.0083` | Pass |
| **Arm E** | `xlm-r-large` + `CRF` (v2) | **`0.9191 ± 0.0022`** | **`0.7650 ± 0.0165`** | **`0.9015 ± 0.0011`** | **`0.8470 ± 0.0073`** | **`0.8260 ± 0.0309`** | **`0.0095 ± 0.0024`** | `0.2361 ± 0.0262` | **`0.8670 ± 0.0043`** | **Winner** |

### 2.2 Per-seed validation breakdown

| Arm / Seed | Run ID (short) | Train time (min) | `resplit_val_f1` | `val_PER` | `val_ORG` | `val_LOC` | `val_lc_f1` | `val_up_f1` | `neg_val_fp` | `gen_val_f1` (`ORG` / `news` / `lc` / `allcaps` / `hard_neg_fp`) | `val_composite` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| v1 `C+neg` s42 | `b4d41adb` | — | 0.9060 | 0.8860 | 0.7387 | 0.9354 | 0.4381 | 0.4299 | 0.0122 | `0.6977` (`0.6500` / `0.8539` / `0.4681` / `0.6667` / `0.0800`) | 0.7607 |
| v1 `C+neg` s43 | `80775958` | — | 0.9089 | 0.8914 | 0.7495 | 0.9368 | 0.5358 | 0.4334 | 0.0245 | `0.7326` (`0.7407` / `0.9318` / `0.5106` / `0.5714` / `0.0800`) | 0.7858 |
| v1 `C+neg` s44 | `f03e226f` | — | 0.9126 | 0.9120 | 0.7421 | 0.9364 | 0.5749 | 0.5246 | 0.0122 | `0.7079` (`0.6905` / `0.9091` / `0.5098` / `0.5556` / `0.0800`) | **0.7869** |
| Arm D s42 | `fa07bf89` | 13.56 | 0.9132 | 0.9003 | 0.7654 | 0.9382 | 0.8923 | 0.7898 | 0.0122 | `0.7385` (`0.6304` / `0.8090` / `0.7576` / `0.5641` / `0.0400`) | 0.8455 |
| Arm D s43 | `1226dd1a` | 13.56 | 0.9093 | 0.9014 | 0.7599 | 0.9322 | 0.8632 | 0.7225 | 0.0327 | `0.7379` (`0.6804` / `0.8864` / `0.7463` / `0.5217` / `0.1600`) | 0.8382 |
| Arm D s44 | `0bdd6073` | 12.92 | 0.9102 | 0.9030 | 0.7211 | 0.9402 | 0.8912 | 0.7822 | 0.0163 | `0.8367` (`0.8000` / `0.8864` / `0.8824` / `0.6667` / `0.0400`) | **0.8548** |
| Arm E s42 | `48be9dad` | 36.84 | 0.9216 | 0.9233 | 0.7819 | 0.9408 | 0.9018 | 0.8415 | 0.0082 | `0.7940` (`0.7423` / `0.8764` / `0.9275` / `0.4324` / `0.1200`) | 0.8652 |
| Arm E s43 | `ef42041f` | 37.05 | 0.9179 | 0.9140 | 0.7490 | 0.9442 | 0.9025 | 0.8442 | 0.0122 | `0.8283` (`0.7755` / `0.8764` / `0.9412` / `0.5641` / `0.0800`) | 0.8639 |
| Arm E s44 | `cc36f09d` | 33.88 | 0.9178 | 0.9091 | 0.7640 | 0.9431 | 0.9003 | 0.8553 | 0.0082 | `0.8557` (`0.8172` / `0.8864` / `0.9552` / `0.6316` / `0.0400`) | **0.8720** |

**Operational note (`/kaggle/working` 20 GB disk quota on Arm E):** During the first 2×T4 Kaggle session (GPU0: `s42` then `s44`; GPU1: `s43`), simultaneous epoch-2 `xlm-roberta-large` optimizer checkpoints exhausted the 20 GB `/kaggle/working` disk (`inline_container.cc` write failure on `s42` and `s43`), after which `s44` ran sequentially on GPU0 and finished cleanly (`rc=0`). In a second session, `checkpoints/` was symlinked to `/tmp/checkpoints` with **zero changes** to data, splits, seeds, or hyperparameters, and both `s42` and `s43` completed cleanly.

---

## 3. One-Shot Frozen Test Evaluation

### 3.1 `test_gold.conll` (`1,677` sentences, `1,428` groups, `2,522` gold spans) — locked `seed=44` models

| Model | `bootstrap_ci` F1 `[95% cluster CI]` | `seqeval` F1 (`P` / `R`) | `PER` F1 | `ORG` F1 | `LOC` F1 | `test_lc_f1` | `test_up_f1` | BIO violations |
|---|---|---|---|---:|---:|---:|---:|---:|
| v1 `C+neg` `s44` (`az-ner-xlmr-v1`) | `0.9068 [0.8829, 0.9273]` | `0.9080` (`0.9002` / `0.9159`) | 0.9135 | 0.7348 | 0.9291 | 0.5802 | 0.5290 | 7 |
| Arm D `s44` (`az-ner-xlmr-base-v2`) | `0.9112 [0.8888, 0.9314]` | `0.9112` (`0.9112` / `0.9112`) | 0.9231 | 0.7516 | 0.9295 | 0.8753 | 0.7901 | **0** |
| **Arm E `s44` (`az-ner-xlmr`)** | **`0.9211 [0.9018, 0.9387]`** | **`0.9211`** (`0.9235` / `0.9187`) | **0.9378** | **0.7789** | **0.9353** | **0.8875** | **0.8550** | **0** |

*(Note: `seqeval` `0.9080` vs `bootstrap_ci` `0.9068` on v1 differs by `0.0012` due to how orphan `I-` BIO violations are chunked; with `BIO = 0` on Arms D and E, the two match identically. Kaggle T4 in-run `fp16` logged `0.9207` (`2,316` correct spans) vs local fp32 evaluation `0.9211` (`2,317` correct spans — 1 span difference).)*

Span error breakdown (`2,522` gold spans, locked `seed=44`):

| Model | `correct` | `wrong_type` | `boundary` | `boundary_and_type` | `missed` | `spurious` |
|---|---:|---:|---:|---:|---:|---:|
| v1 `C+neg` `s44` | 2,310 | 61 | 74 | 17 | **60** | 99 |
| Arm D `s44` | 2,298 | 65 | 66 | 12 | 81 | 75 |
| **Arm E `s44`** | **2,317** | **47** | **56** | **10** | 92 | **71** |

### 3.2 Paired cluster bootstrap on `test_gold.conll` (`1,000` group resamples, `seed=42`)

| Comparison (`A - B`) | Locked `s44` Overall `Δ [95% CI]` (`p`) | Locked `s44` `ORG` `Δ [95% CI]` (`p`) | Per-seed Overall `Δ` (`s42 / s43 / s44`) | Per-seed `ORG Δ` (`s42 / s43 / s44`) |
|---|---|---|---|---|
| Arm D vs v1 | `+0.0044 [-0.0029, +0.0126]` (`0.886`) | `+0.0215 [-0.0120, +0.0566]` (`0.901`) | `+0.0115 / -0.0012 / +0.0044` | `+0.0314 / +0.0231 / +0.0215` |
| **Arm E vs v1** | **`+0.0143 [+0.0053, +0.0243]` (`1.000`)** | **`+0.0489 [+0.0093, +0.0911]` (`0.992`)** | **`+0.0235 / +0.0105 / +0.0139`** | **`+0.0444 / +0.0438 / +0.0489`** |
| **Arm E vs Arm D** | **`+0.0099 [+0.0026, +0.0178]` (`0.997`)** | `+0.0274 [-0.0024, +0.0574]` (`0.958`) | **`+0.0120 / +0.0117 / +0.0095`** | `+0.0130 / +0.0207 / +0.0274` |

`Arm E vs v1` has a strictly positive 95% cluster bootstrap CI on **both overall F1 and `ORG` F1 across all 3 seeds**.

### 3.3 `generalization_test.jsonl` (`100` sentences = `4 × 25`, `99` spans) & `az_negatives_test.jsonl` (`245` sentences)

Locked `seed=44` packaged models:

| Model | `gen_test` Micro F1 (`P` / `R`) | `PER` | `ORG` | `LOC` | `news_official` (25) | `informal_lowercase` (25) | `allcaps_official` (25) | `hard_negatives` FP (25) | `neg_test_fp` | `neg_test_fp_lc` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| v1 `C+neg` `s44` | `0.7143` (`0.7831` / `0.6566`) | 0.8372 | 0.7021 | 0.6222 | 0.9032 | 0.4783 | 0.6667 | `0.2000` (5/25) | `0.0041` | `0.0000` |
| Arm D `s44` | `0.8223` (`0.8265` / `0.8182`) | 0.9545 | 0.7579 | 0.8276 | 0.9032 | 0.8125 | 0.7222 | `0.1200` (3/25) | `0.0122` | `0.0082` |
| **Arm E `s44`** | **`0.8718`** (`0.8854` / `0.8586`) | **1.0000** | **0.8298** | **0.8421** | **0.9130** | **0.9091** | **0.7429** | **`0.0800`** (2/25) | **`0.0041`** | **`0.0000`** |

### 3.4 Three-seed test summary (`mean ± std`, seeds `42, 43, 44`)

| Metric | v1 `C+neg` | Arm D (`base + CRF`) | Arm E (`large + CRF`) |
|---|---:|---:|---:|
| `resplit_test_f1` | `0.9028 ± 0.0054` | `0.9077 ± 0.0037` | **`0.9187 ± 0.0029`** |
| `resplit_test_PER_f1` | `0.9107 ± 0.0095` | `0.9197 ± 0.0033` | **`0.9334 ± 0.0053`** |
| `resplit_test_ORG_f1` | `0.7316 ± 0.0062` | `0.7485 ± 0.0036` | **`0.7689 ± 0.0088`** |
| `resplit_test_LOC_f1` | `0.9267 ± 0.0040` | `0.9256 ± 0.0045` | **`0.9346 ± 0.0026`** |
| `resplit_test_f1_dedup` (`1,483` sents) | `0.8994 ± 0.0037` | `0.9054 ± 0.0044` | **`0.9153 ± 0.0034`** |
| `resplit_test_recall_seen` | `0.9608 ± 0.0035` | `0.9625 ± 0.0004` | **`0.9713 ± 0.0014`** |
| `resplit_test_recall_unseen` | `0.8462 ± 0.0151` | `0.8480 ± 0.0018` | **`0.8589 ± 0.0076`** |
| `test_gold` BIO violations (3-seed sum) | `49` (`16+26+7`) | **`0`** | **`0`** |
| `gen_test_f1` | — | `0.7869 ± 0.0350` | **`0.8583 ± 0.0183`** |
| `gen_test_ORG_f1` | — | `0.7403 ± 0.0240` | **`0.8500 ± 0.0185`** |
| `gen_test_lc_f1` | — | `0.8101 ± 0.0397` | **`0.8913 ± 0.0154`** |
| `gen_test_allcaps_f1` | — | `0.6394 ± 0.0992` | **`0.7710 ± 0.0541`** |
| `gen_test_hard_neg_fp` | — | `0.2267 ± 0.0924` | **`0.1200 ± 0.0400`** |
| `neg_test_fp` | **`0.0041 ± 0.0041`** | `0.0109 ± 0.0024` | **`0.0041 ± 0.0000`** |

---

## 4. Deterministic `DATE` Extractor, Smoke Check, and Measured Latency

`src/dates.py: extract_date_spans` matches Azerbaijani day+month(+year), inflected month names, `DD.MM.YYYY` / `YYYY-MM-DD`, ordinal years/ranges, and Roman/Arabic centuries while preserving 1-to-1 character indices (`_az_lower_1to1`). `NERPipeline(..., include_dates=True)` merges non-overlapping `DATE` spans with neural `PER/ORG/LOC` predictions:

```bash
python -m src.infer \
  --model models/final/az-ner-xlmr \
  --include-dates \
  --text "Azərbaycan Respublikasının Prezidenti İlham Əliyev 2026-cı il mayın 15-də Bakı şəhərində SOCAR və ADA Universitetinin nümayəndələri ilə görüşüb."
```

```json
[
  {"text": "İlham Əliyev", "label": "PER", "start": 38, "end": 50},
  {"text": "2026-cı il mayın 15-də", "label": "DATE", "start": 51, "end": 73},
  {"text": "Bakı", "label": "LOC", "start": 74, "end": 78},
  {"text": "SOCAR", "label": "ORG", "start": 89, "end": 94},
  {"text": "ADA Universitetinin", "label": "ORG", "start": 98, "end": 117}
]
```

End-to-end `NERPipeline(..., include_dates=True)` latency (RTX 3060 Laptop GPU, AMD Ryzen 9 5980HX CPU; PyTorch `fp32`, 25 timed runs after warmup, `p50 / p95`):

| Packaged model | Footprint | Runtime | 18 words | 47 words |
|---|---:|---|---:|---:|
| `az-ner-xlmr` (`xlm-roberta-large + CRF`) | 2.1 GB | PyTorch GPU | `16.6 / 19.1 ms` | `21.2 / 24.7 ms` |
| `az-ner-xlmr` (`xlm-roberta-large + CRF`) | 2.1 GB | PyTorch CPU | `215.8 / 273.0 ms` | `422.7 / 509.6 ms` |
| `az-ner-xlmr-base-v2` (`xlm-roberta-base + CRF`) | 1.1 GB | PyTorch GPU | `10.3 / 11.9 ms` | `12.6 / 13.4 ms` |
| `az-ner-xlmr-base-v2` (`xlm-roberta-base + CRF`) | 1.1 GB | PyTorch CPU | `66.1 / 89.1 ms` | `127.0 / 146.6 ms` |

---

## 5. Limitations

1. **`ORG` remains ~15–16 points behind `PER` and `LOC` on Wikipedia gold (`0.7789` vs `0.9378` / `0.9353`):** Infrastructure/facility names (`Bakı Beynəlxalq Dəniz Ticarət Limanının`, `BAKI METROPOLİTENİ QSC-NİN`) still trigger `ORG ↔ LOC` confusion and legal-suffix boundary drops.
2. **Author-written multi-domain benchmark:** `generalization_test.jsonl` (`100` sentences, `99` spans) is a controlled diagnostic set written by the author rather than a wild-scraped corpus of real news and chat documents; small-slice percentages (`25` sentences per domain) carry ±8–10% binomial uncertainty.
3. **Residual uppercase acronym false positives:** Two of 25 hard-negative test sentences (`CSS` in `HTML və CSS`, `Sİ` in `Sİ alqoritmlərinin`) still trigger spurious `ORG` tags.
4. **CPU footprint of `large + CRF`:** At `2.1 GB` and `216–423 ms` per text on CPU, CPU deployments should prefer the `1.1 GB` `az-ner-xlmr-base-v2` companion (`66–127 ms`, `-1.0` F1 on `test_gold`) or quantized export.
