---
language:
  - az
license: other
license_name: weights-not-released
tags:
  - ner
  - named-entity-recognition
  - azerbaijani
  - xlm-roberta
  - crf
---

# Model Card: `azerbaijani-ner` (`az-ner-xlmr` v2 + rule `DATE` layer)

**The trained model weights are not released.** There is no hosted demo or API. This card documents the architecture, training data, validation-only selection protocol, frozen test measurements, and latency of the packaged v2 and v1 checkpoints so the reported numbers can be audited and reproduced from code (`src/resplit.py`, `src/train.py`, `kaggle/kernels/az-ner-v2-*`). Source code is licensed under [Apache License 2.0](LICENSE); third-party attributions are in [`NOTICE`](NOTICE).

## Model details

| | |
|---|---|
| Task | Word-level Named Entity Recognition (`PER`, `ORG`, `LOC`) + optional deterministic `DATE` extraction on raw Azerbaijani text |
| Primary model (`models/final/az-ner-xlmr/`) | `xlm-roberta-large` + word-level IOB2 `LinearChainCRF` (`src/crf.py`), `seed=44` (`kaggle-v2-armE-large-crf-s44`, MLflow run `cc36f09d528a4e96818255a555b652e9`, `2.1 GB`) |
| Fast companion (`models/final/az-ner-xlmr-base-v2/`) | `xlm-roberta-base` + word-level IOB2 `LinearChainCRF`, `seed=44` (`kaggle-v2-armD-base-crf-s44`, MLflow run `0bdd6073a09e4d1982a4cf8cb1c290fd`, `1.1 GB`) |
| Preserved v1 reference (`models/final/az-ner-xlmr-v1/`) | `xlm-roberta-base` + independent per-token `softmax`, `seed=44` (`kaggle-resplit-armCneg-s44`, MLflow run `f03e226fe82244e3a6a3711e04e82286`, `1.1 GB`) |
| Rule layer (`--include-dates`) | Deterministic 1-to-1 offset-preserving regex extractor (`src/dates.py`), suppressed wherever a match overlaps a neural span |
| Input hygiene & windowing | Mixed-script Latin-Cyrillic homoglyph folding (`src/text.py`), 256-subword sliding window (`stride=192`), `float32` IOB2-masked Viterbi decode |
| Training recipe (v2) | `epochs=4`, `max_length=256`, effective `batch_size=16`, `lr=2e-5` (`large`) / `3e-5` (`base`), differential LRs (`1×` backbone, `3×` classifier, `20×` CRF transitions), `cosine` schedule, `weight_decay=0.01`, `warmup_steps=0.1`, `fp16=True` |
| Selection rule ([`reports/07_v2_generalization_prereg.md`](reports/07_v2_generalization_prereg.md)) | Pre-registered on validation only: `0.45 * resplit_val_f1 + 0.20 * resplit_val_ORG_f1 + 0.15 * val_lc_f1 + 0.20 * gen_val_f1` subject to 3-seed `neg_val_fp <= 0.03` and `resplit_val_f1 >= 0.9008`. **Arm E** won (`0.8670 ± 0.0043` vs Arm D `0.8462 ± 0.0083` vs v1 `0.7778 ± 0.0148`) |

## Intended use

- Extracting person (`PER`), organization (`ORG`), location (`LOC`), and date (`DATE`) spans with exact character offsets from typed Azerbaijani text (news, official headers, encyclopedia text, and lowercase messages).
- Benchmarking data-centric NER improvements (label cleaning, group deduplication, negative sampling, IOB2 sequence constraints) on an agglutinative low-resource language.

Out of scope:
- Privacy redaction or personal-data anonymization (only 4 coarse NER types; see [`azerbaijani-pii`](https://github.com/KazimMammadli/azerbaijani-pii) for 18-type PII masking).
- Languages other than Azerbaijani, or noisy OCR text extracted from scanned page images (not tested).

## Training data and leak-free split

- **Primary gold corpus:** `azWikiNER` v1.0.0 (`16,740` Wikipedia sentences, CC BY-SA 4.0, `doi:10.5281/zenodo.22019336`), mapped to `PER/ORG/LOC` (`GPE` and `FAC → LOC`; remaining 11 categories `→ O`) and clustered via union-find (`src/resplit.py`, `seed=42`) into `14,266` groups across exact duplicates, `Jaccard >= 0.8` near-duplicates, and entity-masked templates capped at `K = 100`:
  - `train_gold.conll`: `13,387` sentences (`11,410` groups)
  - `val_gold.conll`: `1,676` sentences (`1,428` groups)
  - `test_gold.conll`: `1,677` sentences (`1,428` groups)
- **Negatives & v2 train-only augmentations:** `3,000` entity-free sentences from `az_negatives_pool.jsonl` (`neg_ratio ≈ 0.1831`), `2×` `ORG` oversampling (`+1,683`), `2×` hard-empty oversampling (`+744`), seeded lowercase (`12%`) and ALL-CAPS (`6%`) views, and Wikipedia quote normalization (`10%`, `src/augment.py`).
- **Multi-domain diagnostic sets (`data/benchmarks/`, [Hugging Face](https://huggingface.co/datasets/kazimammad/azerbaijani-ner-benchmark)):** `100` validation + `100` test author-written sentences (`4 × 25` across `news_official`, `informal_lowercase`, `allcaps_official`, `hard_negatives`), verified by `tests/test_benchmarks.py` to have zero sentence, template, or entity overlap with each other and zero sentence overlap with `resplit` and `az_negatives`.

## Evaluation

Source: [`reports/07_v2_generalization.md`](reports/07_v2_generalization.md) and [`reports/06_resplit.md`](reports/06_resplit.md). Confidence intervals on `test_gold.conll` use 1,000-resample cluster bootstrap (`seed=42`) over the `1,428` test clusters.

### 1. Locked packaged models (`seed=44`, one-shot frozen test sets)

| Model | `test_gold` F1 `[95% cluster CI]` | `PER` | `ORG` | `LOC` | `test_lc_f1` | `test_up_f1` | BIO viol. | `gen_test` F1 (`news` / `lc` / `allcaps` / `hard_neg_fp`) | `neg_test_fp` |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `az-ner-xlmr-v1` (v1 `C+neg`) | `0.9068 [0.8829, 0.9273]` | 0.9135 | 0.7348 | 0.9291 | 0.5802 | 0.5290 | 7 | `0.7143` (`0.9032` / `0.4783` / `0.6667` / `0.2000`) | 0.0041 |
| `az-ner-xlmr-base-v2` (Arm D) | `0.9112 [0.8888, 0.9314]` | 0.9231 | 0.7516 | 0.9295 | 0.8753 | 0.7901 | **0** | `0.8223` (`0.9032` / `0.8125` / `0.7222` / `0.1200`) | 0.0122 |
| **`az-ner-xlmr` (Arm E, primary)** | **`0.9211 [0.9018, 0.9387]`** | **0.9378** | **0.7789** | **0.9353** | **0.8875** | **0.8550** | **0** | **`0.8718`** (`0.9130` / `0.9091` / `0.7429` / `0.0800`) | **0.0041** |

Paired cluster bootstrap on `test_gold.conll`:
- `Arm E s44 - v1 s44`: overall **`+0.0143 [+0.0053, +0.0243]` (`p=1.000`)**, `ORG` **`+0.0489 [+0.0093, +0.0911]` (`p=0.992`)**.
- `Arm E s44 - Arm D s44`: overall **`+0.0099 [+0.0026, +0.0178]` (`p=0.997`)**, `ORG` `+0.0274 [-0.0024, +0.0574]` (`p=0.958`).

### 2. Three-seed summary (`seeds 42, 43, 44`, `mean ± std`)

- **Arm E (`xlm-roberta-large + CRF`):** `test_gold` F1 `0.9187 ± 0.0029` (`PER 0.9334 ± 0.0053`, `ORG 0.7689 ± 0.0088`, `LOC 0.9346 ± 0.0026`, `-194` template sensitivity F1 `0.9153 ± 0.0034`, `BIO = 0`), `gen_test` F1 `0.8583 ± 0.0183` (`ORG 0.8500 ± 0.0185`, `lc 0.8913 ± 0.0154`, `allcaps 0.7710 ± 0.0541`, `hard_neg_fp 0.1200 ± 0.0400`), `neg_test_fp = 0.0041 ± 0.0000`.
- **Arm D (`xlm-roberta-base + CRF`):** `test_gold` F1 `0.9077 ± 0.0037` (`PER 0.9197 ± 0.0033`, `ORG 0.7485 ± 0.0036`, `LOC 0.9256 ± 0.0045`, `-194` sensitivity F1 `0.9054 ± 0.0044`, `BIO = 0`), `gen_test` F1 `0.7869 ± 0.0350`, `neg_test_fp = 0.0109 ± 0.0024`.
- **v1 `C+neg` (`xlm-roberta-base + softmax`):** `test_gold` F1 `0.9028 ± 0.0054` (`PER 0.9107 ± 0.0095`, `ORG 0.7316 ± 0.0062`, `LOC 0.9267 ± 0.0040`, `-194` sensitivity F1 `0.8994 ± 0.0037`, 3-seed BIO violations `49`), `neg_test_fp = 0.0041 ± 0.0041`.

Disclosures:
- **Zero-shot `GPE` in `azWikiNER`:** `14,001` of `17,184` corpus `LOC` spans originate from `azWikiNER`'s unverified zero-shot `GPE` layer rather than span-by-span human review.
- **Author-written multi-domain benchmark:** `generalization_test.jsonl` (`100` sentences, `99` spans) is a small controlled diagnostic set written by the author, not an independently sampled corpus of wild documents.
- **Residual capped-template overlap:** `194 / 1,677` (`11.6%`) `test_gold` sentences belong to one of 9 trivial templates capped at `K = 100`; excluding all 194 sentences leaves every model ranking unchanged.

### 3. Latency (RTX 3060 Laptop GPU, AMD Ryzen 9 5980HX CPU; `p50 / p95`)

End-to-end `NERPipeline(..., include_dates=True)` in PyTorch `fp32` (25 timed runs after warmup):

| Model | Size | Runtime | 18 words | 47 words |
|---|---:|---|---:|---:|
| `az-ner-xlmr` (`large + CRF`) | 2.1 GB | PyTorch GPU | `16.6 / 19.1 ms` | `21.2 / 24.7 ms` |
| `az-ner-xlmr` (`large + CRF`) | 2.1 GB | PyTorch CPU | `215.8 / 273.0 ms` | `422.7 / 509.6 ms` |
| `az-ner-xlmr-base-v2` (`base + CRF`) | 1.1 GB | PyTorch GPU | `10.3 / 11.9 ms` | `12.6 / 13.4 ms` |
| `az-ner-xlmr-base-v2` (`base + CRF`) | 1.1 GB | PyTorch CPU | `66.1 / 89.1 ms` | `127.0 / 146.6 ms` |

## Limitations

- Weights are not released.
- `ORG` remains ~15–16 F1 points below `PER` and `LOC` on Wikipedia gold (`0.7789` vs `0.9378` / `0.9353`); public facilities/ports (`Bakı Beynəlxalq Dəniz Ticarət Limanının`) can flip to `LOC`, and ALL-CAPS legal suffixes (`QSC-NİN`, `ASC-NİN`) can be dropped at span tails.
- Sentence-internal uppercase technical acronyms (`CSS`, `Sİ`) still cause occasional false `ORG` predictions (`2 / 25` hard-negative test sentences).
- `DATE` extraction is rule-based (`src/dates.py`): relative expressions (`dünən`, `gələn həftə`) and durations (`3 il`) are excluded by design ([`GUIDELINES.md`](GUIDELINES.md)), and ambiguous calendar strings outside covered Azerbaijani patterns are not matched.
- Tested only on clean typed Azerbaijani text, not on OCR output.

## Weights and licence

Weights are not released. Source code: [Apache License 2.0](LICENSE). Reports, guidelines, and `data/benchmarks/`: CC BY 4.0. Third-party attributions: [`NOTICE`](NOTICE).
