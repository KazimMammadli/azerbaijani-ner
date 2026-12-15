# Report 05 (Pre-Registration): Entity-Free Negative Sentences

Committed prior to running the negative-ratio training jobs.

## 1. Hypothesis

Adding entity-free ("negative") Azerbaijani sentences to training reduces the false-positive (FP) rate on entity-free text without degrading gold NER F1. Because WikiANN `az` contains `0 / 10,000` entity-free training sentences, models trained on WikiANN alone over-predict entities on ordinary prose.

- **FP metric (`src/negatives.py: fp_rate`):** Share of entity-free evaluation sentences in which the model predicts at least one entity span.
- **Lowercase post-filter (`neg_*_fp_lc`):** Auxiliary diagnostic dropping predicted spans whose first token starts with a lowercase letter (`src/negatives.py: lowercase_filter`).

## 2. Experimental Arms

Backbone: `xlm-roberta-base`, WikiANN `az` `train`, `plain` cross-entropy loss, `epochs=3`, `lr=3e-5`, `batch_size=16`, `fp16=True`. Negatives are sampled deterministically by seed from `az_negatives_pool.jsonl` (`3,000` sentences). `az_negatives_validation.jsonl` (`245`) and `az_negatives_test.jsonl` (`245`) are held out and verified to have zero overlap with the training pool and WikiANN test (`src/train.py`).

| Ratio `r` | Added negative sentences (`train = 10,000`) | Total training sentences |
|---:|---:|---:|
| `0.00` (`neg0`) | 0 | 10,000 |
| `0.10` (`neg10`) | 1,111 | 11,111 |
| `0.20` (`neg20`) | 2,500 | 12,500 |

## 3. Validation-Only Selection Rule (3-Seed Protocol)

*(Addendum committed on 2026-12-08 before any multi-seed results existed, expanding the single-seed plan to seeds `42, 43, 44`.)*

- For each ratio `r ∈ {0.00, 0.10, 0.20}`, compute the 3-seed mean `val_f1` (on WikiANN `validation`) and 3-seed mean `neg_val_fp` (raw, without lowercase filtering, on `az_negatives_validation`).
- **Rule:** Among ratios satisfying `mean(val_f1(r)) >= mean(val_f1(neg0)) - 0.01`, select the ratio with the lowest `mean(neg_val_fp)` (ties broken in favor of the smaller ratio).
- Test sets (`wikiann_test`, `azwikiner_test`, `az_negatives_test`) are evaluated once after locking the choice.

## 4. Known Limitations

- The external `az_negatives_*` pool was filtered using capitalization heuristics (estimated ~2–5% residual noise), making it an "easy" negative set without mid-sentence capitalized common nouns or titles (addressed later by hard negatives in v2, Report 07).
- Intra-run epoch checkpointing still tracks WikiANN `validation` F1, which contains no empty sentences.
