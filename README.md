# azerbaijani-ner

[![tests](https://github.com/KazimMammadli/azerbaijani-ner/actions/workflows/tests.yml/badge.svg)](https://github.com/KazimMammadli/azerbaijani-ner/actions/workflows/tests.yml) [![license: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue)](LICENSE) ![python 3.11](https://img.shields.io/badge/python-3.11-blue)

Named entity recognition for Azerbaijani text (`PER`, `ORG`, `LOC`, plus rule-based `DATE`): a leakage audit of WikiANN `az`, a union-find leak-free group re-split of human-corrected `azWikiNER`, a pure-PyTorch word-level IOB2 `LinearChainCRF` head on `xlm-roberta-large` and `base`, and evaluation across lowercase, ALL-CAPS, homoglyph, and entity-free text.

> **Model weights and third-party corpora (`azWikiNER`, external entity-free negatives) are not released.** There is no hosted demo or API. This repository holds the auditing, re-splitting, training, evaluation, and inference code, annotation guidelines, pre-registered study reports, and the 200-sentence multi-domain benchmark (`data/benchmarks/`, also [on Hugging Face](https://huggingface.co/datasets/kazimammad/azerbaijani-ner-benchmark)).

## Results at a glance

On the leak-free gold Wikipedia test split (`test_gold.conll`, 1,677 sentences in 1,428 clusters), the primary v2 model (Arm E, `xlm-roberta-large + LinearChainCRF`, locked seed 44) reaches **0.9211 strict span F1** (95% cluster bootstrap CI 0.9018 to 0.9387; 3-seed mean 0.9187 ± 0.0029). It beats the v1 `xlm-roberta-base + softmax` model by **+1.43 points overall** (95% CI +0.53 to +2.43) and **+4.89 points on `ORG`** (0.7348 to 0.7789, 95% CI +0.93 to +9.11), with **0 illegal IOB2 transitions** (down from 49 across 3 seeds in v1).

Across non-standard regimes, lowercase `test_gold` F1 rises from **0.580 to 0.888**, ALL-CAPS `test_gold` F1 rises from **0.529 to 0.855**, multi-domain benchmark F1 rises from **0.714 to 0.872**, and false positives on entity-free sentences stay at **0.41%** (1 of 245 sentences, down from 34.7% on plain WikiANN-trained XLM-R).

Read these numbers with their caveats: `test_gold.conll` is still Wikipedia text; `GPE` spans in `azWikiNER` (mapped to `LOC`) come from an unverified zero-shot pass rather than span-by-span human review, so `PER` (0.938) and `ORG` (0.779) are stricter gold indicators than `LOC` (0.935); and `data/benchmarks/generalization_test.jsonl` is 100 author-written diagnostic sentences (25 per slice), not a wild corpus of real news or chat documents. Full 4-decimal tables and disclosures are in [`MODEL_CARD.md`](MODEL_CARD.md) and [`reports/07_v2_generalization.md`](reports/07_v2_generalization.md).

## Examples

Outputs of `NERPipeline("models/final/az-ner-xlmr", include_dates=True)` (Arm E, seed 44), including two failure cases from `generalization_test.jsonl`:

| # | Input | Output (`label`: span) |
|---|---|---|
| 1 | `Azərbaycan Respublikasının Prezidenti İlham Əliyev 2026-cı il mayın 15-də Bakı şəhərində SOCAR və ADA Universitetinin nümayəndələri ilə görüşüb.` | `PER`: İlham Əliyev · `DATE`: 2026-cı il mayın 15-də · `LOC`: Bakı · `ORG`: SOCAR, ADA Universitetinin |
| 2 | `sabah rəşad quliyev kapital bank-ın gəncə filialına gedəcək.` | `PER`: rəşad quliyev · `ORG`: kapital bank-ın · `LOC`: gəncə |
| 3 | `AZƏRBAYCAN DƏMİR YOLLARI QSC-NİN SƏRNİŞİN DAŞIMA QAYDALARI` | `ORG`: AZƏRBAYCAN DƏMİR YOLLARI QSC-NİN |
| 4 | `Аzərbаycаndа ilk prоfessiоnаl xоr mədəniyyətinin bаnisi dаhi Üzeyir Hacıbəyov оlub.` *(mixed Cyrillic letters inside Latin words)* | `LOC`: Аzərbаycаndа · `PER`: Üzeyir Hacıbəyov |
| 5 | `Axşam «Xosrov və Şirin» əsərinin təhlilinə həsr olunmuş müzakirə keçirildi, İKT və ÜDM rəqəmləri də açıqlandı.` | *(no spans predicted)* |
| 6 *(failure)* | `Bakı Beynəlxalq Dəniz Ticarət Limanının yükdaşıma göstəriciləri əhəmiyyətli dərəcədə yüksəldi.` | `LOC`: Bakı Beynəlxalq Dəniz Ticarət Limanının *(expected `ORG`; facility/organization confusion)* |
| 7 *(failure)* | `Veb platforma HTML və CSS standartlarına uyğun yenidən dizayn edildi.` | `ORG`: CSS *(expected no spans; uppercase technical acronym tagged as `ORG`)* |

## Why Azerbaijani NER is hard

- **Case suffixes.** Entities carry agglutinative endings (`Bakıda`, `Əliyevin`, `SOCAR-ın`, `Universitetinin`), so exact dictionary lookup has 0% recall on unseen forms and span boundaries must keep inflected tokens intact ([`GUIDELINES.md`](GUIDELINES.md)).
- **Dotted `İ/i` vs dotless `I/ı`.** Standard Unicode `.lower()` / `.upper()` corrupts `İ` (`İ → i̇` with a combining dot) and `I → i`; `src/text.py` enforces 1-to-1 Azerbaijani casing so character offsets never drift.
- **Mixed Latin-Cyrillic words.** Azerbaijani web and Wikipedia text frequently mixes look-alike Cyrillic letters (`а`, `е`, `о`, `р`, `с`, `х`, `ә`) inside Latin tokens (`Аzərbаycаndа`, `Оsmаnlı`), fragmenting subwords while pure Cyrillic citations (`С. И. Юткевич`) must stay untouched.
- **Leaky, noisy standard benchmarks.** WikiANN `az` test has **19.1% exact duplicates** and **44.0% template duplicates** from train, **0 entity-free sentences**, and only **80.5% F1** against human-corrected `azWikiNER` (`ORG` precision 60.3%; [`reports/01_data_audit.md`](reports/01_data_audit.md), [`reports/04_azwikiner.md`](reports/04_azwikiner.md)).
- **Chat and official headers.** Lowercase messages and ALL-CAPS headings strip the capitalization signal that standard Wikipedia-trained encoders rely on (v1 drops from 0.907 to 0.580 on lowercase and 0.529 on ALL-CAPS).

## How it works

1. **Leak-free group re-split** (`src/resplit.py`): all 16,740 `azWikiNER` segments are clustered via union-find across exact duplicates, near-duplicates (Jaccard ≥ 0.8), and entity-masked templates capped at K = 100 (at the natural corpus frequency gap between 69 and 152), yielding 14,266 clusters split 80/10/10 (13,387 / 1,676 / 1,677) with 0 cross-split group, exact, near-duplicate, or uncapped-template overlap ([`reports/06_resplit.md`](reports/06_resplit.md)).
2. **Homoglyph folding & train-only augmentations** (`src/text.py`, `src/augment.py`): mixed-script tokens are folded 1:1 to Azerbaijani Latin while leaving pure Cyrillic tokens intact. Training mixes 3,000 entity-free sentences (ratio ≈ 0.183), 2× `ORG` and hard-empty oversampling, seeded lowercase/ALL-CAPS views (12% / 6%), and Wikipedia quote cleanup (10%).
3. **Word-level IOB2 `LinearChainCRF`** (`src/crf.py`, `src/train.py`): first-subword emissions are packed into word tensors and decoded in float32 log-space with hard masks forbidding `START → I-X`, `O → I-X`, and `B-X → I-Y` transitions (1× backbone LR, 3× classifier LR, 20× CRF transition LR). Long texts use 256-subword sliding windows (stride 192).
4. **Deterministic `DATE` rule layer** (`src/dates.py`, `src/infer.py`): regex rules extract Azerbaijani day/month/year phrases, inflected months, numeric dates (`DD.MM.YYYY`, `YYYY-MM-DD`), ordinal year ranges, and centuries, dropping any match that overlaps a neural `PER`/`ORG`/`LOC` span.

```mermaid
flowchart LR
    IN(["Raw text"]) --> TOK["1:1 homoglyph fold &<br/>offset tokenizer (src/text.py)"]
    TOK --> ENC["XLM-RoBERTa (large / base)<br/>256-subword sliding window"]
    ENC --> CRF["Word-level IOB2 LinearChainCRF<br/>float32 Viterbi (src/crf.py)"]
    IN -. "--include-dates" .-> DATE["Azerbaijani DATE rules<br/>(src/dates.py)"]
    CRF --> MERGE["Overlap filter & char-offset spans<br/>(src/infer.py)"]
    DATE -.-> MERGE
```

**Latency** (RTX 3060 Laptop GPU, AMD Ryzen 9 5980HX CPU, PyTorch fp32, `include_dates=True`, median p50 on 18 / 47 words):
- Primary `xlm-roberta-large + CRF` (2.1 GB): **16.6 / 21.2 ms** on GPU, **215.8 / 422.7 ms** on CPU.
- Companion `xlm-roberta-base + CRF` (1.1 GB): **10.3 / 12.6 ms** on GPU, **66.1 / 127.0 ms** on CPU (3.3× faster on CPU for −1.0 F1 point on `test_gold`).

## Experimental results

Every model choice and hyperparameter was pre-registered on validation before touching test data (`reports/*_prereg.md`). Uncertainty on `test_gold.conll` uses 1,000-resample **cluster bootstrap** over the 1,428 test groups.

### 1. v1 Softmax vs v2 IOB2 CRF (frozen test sets, locked seed 44)

| System | `test_gold` F1 [95% CI] | `PER` / `ORG` / `LOC` | Lower / CAPS | BIO viol. | `gen_test` F1 (`lc` / `caps` / `fp`) | `neg_fp` |
|---|---|---|---|---:|---|---:|
| v1 `C+neg` (`base + softmax`) | 0.907 [0.883, 0.927] | 0.914 / 0.735 / 0.929 | 0.580 / 0.529 | 7 | 0.714 (0.478 / 0.667 / 0.20) | 0.41% |
| Arm D (`base + CRF`, v2) | 0.911 [0.889, 0.931] | 0.923 / 0.752 / 0.930 | 0.875 / 0.790 | **0** | 0.822 (0.813 / 0.722 / 0.12) | 1.22% |
| **Arm E (`large + CRF`, v2)** | **0.921 [0.902, 0.939]** | **0.938 / 0.779 / 0.935** | **0.888 / 0.855** | **0** | **0.872** (0.909 / 0.743 / 0.08) | **0.41%** |

Three-seed `test_gold` mean ± std (seeds 42, 43, 44): v1 **0.9028 ± 0.0054**, Arm D **0.9077 ± 0.0037**, Arm E **0.9187 ± 0.0029** ([`reports/07_v2_generalization.md`](reports/07_v2_generalization.md)).

### 2. Label quality vs data volume on the leak-free group re-split (`xlm-roberta-base`, 3-seed mean ± std)

| Arm | Training set | `test_gold` F1 (1,677 sents) | Sensitivity F1 (−194 capped) | Unseen recall | `neg_fp` |
|---|---|---:|---:|---:|---:|
| A | Matched silver WikiANN (7,488) | 0.7914 ± 0.0034 | 0.7958 ± 0.0021 | 0.6211 ± 0.0059 | 26.80% |
| B | Matched gold `azWikiNER` (same 7,488) | 0.8949 ± 0.0041 | 0.8917 ± 0.0036 | 0.8555 ± 0.0045 | 2.31% |
| C | Full gold `azWikiNER` (13,387) | **0.9068 ± 0.0033** | **0.9040 ± 0.0038** | **0.8560 ± 0.0058** | 2.31% |
| C+neg | Full gold + 3,000 negatives (16,387) | 0.9028 ± 0.0054 | 0.8994 ± 0.0037 | 0.8462 ± 0.0151 | **0.41%** |

Fixing label noise on the exact same 7,488 sentences (B vs A) adds **+10.35 F1 points** (+23.4 points unseen recall, +11.2 points `ORG`), whereas nearly doubling the gold sentence count (C vs B) adds **+1.19 points** ([`reports/06_resplit.md`](reports/06_resplit.md)).

### Ideas tried and rejected

- **Inverse-sqrt class weighting** (`src/train.py --loss weighted`): hurt both silver WikiANN test (0.8745 vs 0.8849) and clean gold `azWikiNER` (0.7509 vs 0.7613).
- **mBERT** (`bert-base-multilingual-cased`): beat XLM-R on silver WikiANN (0.8973 vs 0.8849) by copying silver projection patterns, but tied on clean gold `azWikiNER` (0.7615 vs 0.7613) while producing false positives on **50.9%** of entity-free sentences (vs XLM-R's 34.7%).
- **Evaluating on raw WikiANN or unsplit `azWikiNER`**: 865 of 1,618 sentences in `azWikiNER`'s published test split overlap with WikiANN `train + validation`, and `azWikiNER` itself retains 26% template overlap before group clustering ([`reports/04_azwikiner.md`](reports/04_azwikiner.md)).

## Limitations

- **`ORG` lags `PER` and `LOC` by ~15–16 points on `test_gold` (0.779 vs 0.938 / 0.935).** Infrastructure and facility names (`Bakı Beynəlxalq Dəniz Ticarət Limanının`) and ALL-CAPS headers (`allcaps_official` F1 0.743) remain the main failure modes.
- **No wild real-document test corpus yet.** Outside Wikipedia, multi-domain evaluation rests on 100 author-written test sentences (`data/benchmarks/generalization_test.jsonl`), and sentence-internal uppercase acronyms (`CSS`, `Sİ`) still trigger occasional false `ORG` spans (2 of 25 hard-negative sentences).
- **Zero-shot `GPE` in `azWikiNER`.** `LOC` scores combine human-verified `LOC`/`FAC` with zero-shot `GPE` spans from `azWikiNER` v1.0.0.
- **Clean typed text only.** Not evaluated on OCR output from scanned documents.

More in [`MODEL_CARD.md`](MODEL_CARD.md#limitations).

## Roadmap

- Curate and doubly annotate a 300–500 sentence real-world news and official-document test set under [`GUIDELINES.md`](GUIDELINES.md) (`src/prepare_testset.py`, `src/agreement.py`).
- Reduce `ORG ↔ LOC` confusion on public facilities and false `ORG` tags on uppercase technical acronyms.
- Export and benchmark quantized ONNX CPU inference alongside the float32 `LinearChainCRF` decoder.

## Repository map

| Path | Content |
|---|---|
| `src/` | `crf.py` (IOB2 `LinearChainCRF`), `train.py`, `predict.py`, `infer.py` (`NERPipeline` CLI), `resplit.py`, `audit.py`, `augment.py`, `text.py`, `dates.py`, `metrics.py`, `negatives.py` |
| `data/benchmarks/` | Frozen 200-sentence multi-domain benchmark (`generalization_val.jsonl`, `generalization_test.jsonl`) and SHA-256 `MANIFEST.json`; also a [Hugging Face dataset](https://huggingface.co/datasets/kazimammad/azerbaijani-ner-benchmark) |
| `data/resplit/` | Group re-split checksums (`MANIFEST.json`) and cluster assignments (`groups.json`; CoNLL text splits regenerated locally) |
| `kaggle/` | Deterministic Kaggle kernel generator (`make_kernel.py`), dataset bundler, MLflow run importer, and v1/v2 job specs |
| `scripts/` | Benchmark builder with cross-split leakage checks (`build_generalization_bench.py`) |
| `notebooks/` | Reproducible WikiANN and `azWikiNER` audit scripts (`01_audit.py`, `05_azwikiner.py`) |
| `reports/` | Numbered pre-registrations and study reports, see [`reports/README.md`](reports/README.md) |
| `tests/` | 23 unit and benchmark-integrity test modules (185 fast tests) |
| `GUIDELINES.md` | Azerbaijani NER annotation guidelines (v1) |
| `MODEL_CARD.md` | Model card, evaluation disclosures, and latency benchmarks |

## Running the code

```bash
pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
pytest -m "not slow"
```

Tests that require the unreleased `azWikiNER` files or regenerated `data/resplit/*.conll` splits skip automatically (185 passed, 2 skipped). Optional environment variable for dataset/leakage scripts: `AZ_NEGATIVES_DIR=/path/to/negatives`.

Inference with a locally reproduced checkpoint (`src/train.py` / `kaggle/kernels/az-ner-v2-*`):

```bash
python -m src.infer --model models/final/az-ner-xlmr --include-dates \
  --text "Azərbaycan Respublikasının Prezidenti İlham Əliyev 2026-cı il mayın 15-də Bakı şəhərində SOCAR və ADA Universitetinin nümayəndələri ilə görüşüb."
```

```python
from src.infer import NERPipeline

pipe = NERPipeline("models/final/az-ner-xlmr", include_dates=True)
spans = pipe("ADA Universitetinin nümayəndələri 15 may 2026-cı ildə Bakıda görüşüb.")
```

## Related repositories

- **[`azerbaijani-pii`](https://github.com/KazimMammadli/azerbaijani-pii)** — Personal-data (PII) detection and masking for Azerbaijani text (18 PII labels, synthetic document generator, GLiNER training, structural post-processor, and leakage evaluation).
- **`azerbaijani-ner`** *(this repository; internal experiment/Kaggle codename `az-ner`)* — Leak-free supervised encoder NER (`xlm-roberta-large` / `base` + word-level IOB2 `LinearChainCRF` + deterministic `DATE` rules).
- **[`az-llm-extractor`](https://github.com/KazimMammadli/az-llm-extractor)** — Guided JSON structured extraction (`Ollama` / `vLLM`), kNN few-shot prompting, logprob confidence calibration, QLoRA fine-tuning, and Label Studio pre-labeling benchmarked against fine-tuned XLM-R.

## Licence

- Code (`src/`, `scripts/`, `notebooks/`, `kaggle/`, `tests/`): [Apache License 2.0](LICENSE).
- Documentation, guidelines, reports, and original benchmarks (`README.md`, `MODEL_CARD.md`, `GUIDELINES.md`, `reports/`, `data/benchmarks/`): CC BY 4.0.
- Third-party datasets and pretrained backbones keep their own licences; see [`NOTICE`](NOTICE) and [`CITATION.cff`](CITATION.cff).
