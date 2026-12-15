# Report 07 (Pre-Registration): Multi-Domain Generalization, `ORG` Hardening, and Word-Level IOB2 CRF (v2)

Committed prior to running any v2 training job. All diagnostics below were computed strictly on `train_gold.conll`, `val_gold.conll`, and `generalization_val.jsonl` (`test_gold.conll` and `generalization_test.jsonl` untouched).

## 1. Validation Diagnostics on the v1 Model

Evaluating the v1 winner (`kaggle-resplit-armCneg-s44`, `xlm-roberta-base` + independent per-token `softmax`) on validation slices exposed four concrete failure modes outside clean mixed-case Wikipedia prose:

1. **Case fragility:** Standard `val_gold` F1 is `0.9126`, but all-lowercase `val_gold` (`val_lc_f1`, chat/search query simulation) collapses to **`0.5749`** (`ORG 0.4406`), and ALL-CAPS `val_gold` (`val_up_f1`, document headers) collapses to **`0.5246`** (`ORG 0.3893`).
2. **`ORG` boundary fragmentation and illegal IOB2 transitions:** `train_gold.conll` has only `1,938` `ORG` spans vs `13,750` `LOC` spans. On `val_gold`, `40%` (`26/65`) of `ORG` errors are boundary splits across multi-word institution names and `35%` (`23/65`) are `ORG ↔ LOC/PER` confusions. Unconstrained `softmax` also produces **`22` illegal IOB2 transitions** (`14` orphan `O → I-X` and `8` `B-X → I-Y`) on `val_gold`.
3. **Hard-negative false positives:** While easy entity-free FP (`neg_val_fp`) is `0.0122`, the `96` entity-free `val_gold` sentences containing mid-sentence capital letters (`val_hard_empty_fp`: work titles, events, roles, ethnonyms) suffer a **`20.8%` (`0.2083`)** FP rate.
4. **Mixed Latin-Cyrillic homoglyphs & domain gap:** `533` tokens in `train_gold` and `39` in `val_gold` mix visually identical Cyrillic and Latin letters inside a single word (`Оsmаnlı`, `Nəhаyət`), corrupting subword splits. On the 4-slice `generalization_val.jsonl` (`100` sentences), v1 scores **`0.7079`** (`news_official 0.9091`, `informal_lowercase 0.5098`, `allcaps_official 0.5556`, `hard_negatives` FP `0.0800`).

## 2. Frozen Evaluation Sets (SHA-256)

| Dataset | Sentences | Role | SHA-256 |
|---|---:|---|---|
| `data/resplit/test_gold.conll` | 1,677 (1,428 groups) | Primary gold Wikipedia test (unchanged from v1) | `a11c78d80b68...` (`data/resplit/MANIFEST.json`) |
| `data/benchmarks/generalization_val.jsonl` | 100 (`4 × 25`) | Multi-domain validation & model selection | `1417d2e860cca4a8d9c0dd115b8484300eb0388c056a1e558012b61a3a7b9a5f` |
| `data/benchmarks/generalization_test.jsonl` | 100 (`4 × 25`) | Frozen multi-domain one-shot test | `cc2a546f876aa8d2ca082cad0ecf7ecdecf04644261cc3554c8323b1ae9fed95` |
| `az_negatives_test.jsonl` | 245 | Easy entity-free FP test (unchanged from v1) | `9870bd2286565758b829ad757bdf5df7c947791b81671381e8e6a30c7df908a5` |

`generalization_val.jsonl` and `generalization_test.jsonl` are author-written benchmarks verified by `tests/test_benchmarks.py` to have **0** exact, template, or entity overlap with each other and **0** exact overlap with `resplit` and `az_negatives`.

## 3. Hypotheses & Arms (Seeds `42, 43, 44`)

- **H1 (`Arm D` vs v1 `C+neg`, same `xlm-roberta-base` size):** Adding a word-level IOB2-masked `LinearChainCRF` (`src/crf.py`), 1:1 mixed-token homoglyph folding (`src/text.py`), and seeded train-only `ORG` (`2×`), hard-empty (`2×`), casing (`12%` lower, `6%` upper), and de-wiki quote (`10%`) augmentations (`src/augment.py`) eliminates BIO violations (`0`) and sharply raises lowercase, ALL-CAPS, and multi-domain F1 without degrading `test_gold.conll`.
- **H2 (`Arm E` `xlm-roberta-large + CRF` vs `Arm D` `xlm-roberta-base + CRF`):** Scaling the identical v2 recipe to `xlm-roberta-large` (24 layers, hidden size 1024) further improves overall `test_gold` F1, `ORG` F1, and unseen-entity recall.

Shared v2 training config: `train_gold.conll` (`13,387`) + `az_negatives_pool.jsonl` (`3,000`), `epochs=4`, `max_length=256`, `cosine` schedule, `weight_decay=0.01`, `warmup_steps=0.1`, `fp16=True`, differential LRs (`1×` backbone, `3×` classifier, `20×` CRF transitions), effective `batch_size=16` (`16×1` at `lr=3e-5` for `Arm D`; `8×2` at `lr=2e-5` for `Arm E`).

## 4. Validation-Only Selection Rule

No test file participates in model or seed selection.

1. **Safety guardrails (3-seed mean):**
   - `mean(neg_val_fp) <= 0.03`
   - `mean(resplit_val_f1) >= mean(resplit_val_f1(C+neg)) - 0.005 = 0.9008`
2. **Composite validation objective:**
   $$\text{val\_composite} = 0.45 \cdot \text{resplit\_val\_f1} + 0.20 \cdot \text{resplit\_val\_ORG\_f1} + 0.15 \cdot \text{val\_lc\_f1} + 0.20 \cdot \text{gen\_val\_f1}$$
3. The arm with the highest 3-seed mean `val_composite` wins; its highest-`val_composite` seed becomes the primary model (`models/final/az-ner-xlmr/`), while the top seed of `Arm D` is packaged as the fast companion (`models/final/az-ner-xlmr-base-v2/`) and v1 is preserved (`models/final/az-ner-xlmr-v1/`).
