# Report 06 (Pre-Registration): Leak-Free Group Re-Split & Silver vs Gold

Committed prior to running any training job on the re-split corpus.

## 1. Context

Standard WikiANN `az` test contains 19.1% exact duplicates and 44.0% template duplicates overlapping with train (`reports/01_data_audit.md`), and even `azWikiNER`'s original test split retains 26% template overlap (`424 / 1,618` sentences). Moreover, WikiANN labels are silver hyperlink projections while `azWikiNER` provides human-corrected gold annotations (`reports/04_azwikiner.md`).

All `16,740` `azWikiNER` sentences were pooled and re-split 80/10/10 at the union-find cluster level via `src/resplit.py` (`data/resplit/MANIFEST.json`, `data/resplit/groups.json`). Every experimental arm is evaluated on the identical gold validation set (`val_gold.conll`, `1,676` sentences / `1,428` groups) and gold test set (`test_gold.conll`, `1,677` sentences / `1,428` groups). Silver labels are never used for evaluation.

## 2. Hypotheses

- **H1 (Label quality at equal data, `B > A`):** On the exact same `7,488` matched training sentences, human-corrected gold labels (`Arm B`) outperform silver WikiANN labels (`Arm A`) in strict span F1 on `test_gold.conll`.
- **H2 (Gold data volume, `C >= B`):** Expanding from the `7,488` matched gold sentences to all `13,387` gold training sentences (`Arm C`) maintains or improves `test_gold.conll` F1.
- **Auxiliary (`C+neg` vs `C`):** Adding entity-free negative sentences reduces `neg_test_fp` without a sharp drop in gold test F1.

## 3. Experimental Arms

Backbone: `xlm-roberta-base`, `plain` loss, `3` epochs, `lr=3e-5`, `fp16=True`, `adamw_torch_fused`, `warmup_steps=0.1`. Every arm runs across 3 fixed seeds: **`42, 43, 44`**.

| Arm | Training labels | Training file | Sentences |
|---|---|---|---:|
| `A` | Silver (WikiANN) | `data/resplit/train_matched_silver.conll` | 7,488 |
| `B` | Gold (`azWikiNER`) | `data/resplit/train_matched_gold.conll` | 7,488 (identical tokens to `A`; only labels differ) |
| `C` | Gold (`azWikiNER`) | `data/resplit/train_gold.conll` | 13,387 |
| `C+neg` | Gold + entity-free negatives | `data/resplit/train_gold.conll` + `az_negatives_pool.jsonl` | 16,387 (`13,387 + 3,000`, ratio `≈ 0.1831`; see Addendum 2) |

## 4. Batch-Size Selection Rule (Validation Only)

- Compare `batch_size = 16` vs `batch_size = 32` once on `Arm C, seed=42`, evaluated strictly on `val_gold.conll` (the batch-size kernel does not mount or load `test_gold.conll`).
- Select the batch size with higher `val_f1`; if `|Δ val_f1| < 0.001`, keep `16`.
- Apply the chosen batch size uniformly across all final arms (`A`, `B`, `C`, `C+neg`; seeds `42, 43, 44`). Within each run, `load_best_model_at_end=True` selects checkpoints solely on `val_gold.conll`.

## 5. Metrics and Uncertainty

- **Primary metric:** Strict IOB2 micro span F1 (`seqeval`, types `PER`, `ORG`, `LOC`) on `test_gold.conll`.
- **Confidence intervals:** **Cluster bootstrap** (`src/metrics.py: bootstrap_ci(..., groups=groups["test_gold"])`, `1,000` group resamples, `seed=42`). Groups — not individual sentences — are resampled because sentences inside the same template/near-duplicate cluster are not independent.
- **Paired comparisons:** Per-seed paired cluster bootstrap (`paired_bootstrap(..., groups=groups["test_gold"])`) for `B vs A`, `C vs B`, and `C+neg vs C`, alongside 3-seed `mean ± std`.
- **Secondary metrics:** Per-type F1 (`PER`, `ORG`, `LOC`), `seen_recall` vs `unseen_recall`, span `error_breakdown`, and entity-free false-positive rate (`neg_test_fp`, `neg_test_fp_lc`).

## 6. Known Limitations & Pre-Result Addenda

- **Unverified `GPE` in `azWikiNER`:** `GPE` spans map to `LOC` (`reports/04_azwikiner.md`), so `PER` and `ORG` carry stronger human-gold guarantees than `LOC`.
- **Addendum 1 (2026-12-08, committed before results):**
  - *Sensitivity check:* Report `test_gold.conll` F1 both on all `1,677` sentences and on the `1,483` sentences remaining after excluding the `194` sentences that share one of the 9 capped trivial templates (`K = 100`) with train.
  - *Entity-free difference between `A` and `B`:* `Arm B` contains `614` entity-free sentences (segments whose only `azWikiNER` spans belonged to out-of-scheme types mapped to `O`), whereas `Arm A` has `0`. This is an inherent property of the label correction and is noted when interpreting `neg_test_fp`.
- **Addendum 2 (2026-12-08, committed before `C` / `C+neg` runs):**
  - *Batch size:* `Arm C seed 42` validation yielded `val_f1 = 0.9104` (`bs=16`) vs `0.9105` (`bs=32`); `|Δ| = 0.0001 < 0.001`, locking **`batch_size = 16`**.
  - *Negative ratio for `C+neg`:* Report 05 selected `r = 0.20`, which would require `3,348` negatives for `13,387` training sentences, exceeding the `3,000`-sentence `az_negatives_pool.jsonl`. Rather than introducing unverified external text, all `3,000` pool sentences are used (`3000 / 16387 ≈ 0.1831`).
