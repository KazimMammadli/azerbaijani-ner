# Report 05: Entity-Free Negative Sentences Experiment

Pre-registration: [`reports/05_negatives_prereg.md`](05_negatives_prereg.md).
Runs: Kaggle (`az-ner-negatives-train`, `az-ner-neg-seeds`), `xlm-roberta-base`, `plain` loss, `3` epochs, `lr=3e-5`, `batch_size=16`, `fp16`, seeds `42, 43, 44`, logged to MLflow.

## 1. Validation Selection

Under the pre-registered 3-seed rule (`mean(val_f1(r)) >= mean(val_f1(neg0)) - 0.01 = 0.8982`, minimize raw `mean(neg_val_fp)`):

| Ratio | Added negatives (total train) | `val_f1` (`mean ± std`) | Seeds (`42 / 43 / 44`) | `neg_val_fp` (`mean ± std`) | Seeds (`42 / 43 / 44`) | `neg_val_fp_lc` (`mean ± std`) | Passes `>= 0.8982`? |
|---|---:|---|---|---|---:|---|---|
| `0.00` (`neg0`) | 0 (10,000) | `0.9082 ± 0.0016` | `0.9100 / 0.9077 / 0.9070` | `0.4027 ± 0.0340` | `0.3918 / 0.4408 / 0.3755` | `0.2939 ± 0.0212` | Yes (baseline) |
| `0.10` (`neg10`) | 1,111 (11,111) | `0.9028 ± 0.0048` | `0.8974 / 0.9068 / 0.9041` | `0.0599 ± 0.0062` | `0.0653 / 0.0612 / 0.0531` | `0.0517 ± 0.0062` | Yes |
| **`0.20` (`neg20`)** | **2,500 (12,500)** | **`0.9028 ± 0.0027`** | `0.9050 / 0.9037 / 0.8998` | **`0.0367 ± 0.0163`** | `0.0367 / 0.0204 / 0.0531` | **`0.0299 ± 0.0125`** | **Yes (selected)** |

Both `neg10` and `neg20` clear the `0.8982` validation F1 floor; **`0.20` (`neg20`)** wins with the lowest `neg_val_fp` (`0.0367` vs `0.0599`).

## 2. One-Shot Test Results (`neg0` vs `neg20`)

3-seed `mean ± sample std` (`ddof=1`):

| Configuration | WikiANN `test` F1 | WikiANN `dedup` F1 | Clean `azwikiner_test` F1 | `neg_test_fp` (raw) | `neg_test_fp_lc` |
|---|---:|---:|---:|---:|---:|
| `neg0` | `0.8849 ± 0.0059` | `0.8541 ± 0.0119` | `0.7613 ± 0.0005` | `0.3469 ± 0.0268` | `0.2694 ± 0.0248` |
| **`neg20`** | `0.8748 ± 0.0075` | `0.8374 ± 0.0104` | **`0.7641 ± 0.0107`** | **`0.0163 ± 0.0041`** | **`0.0136 ± 0.0024`** |

Per-seed 95% sentence bootstrap CIs (`1,000` resamples, `seed=42`):

| Run | WikiANN `test` F1 `[95% CI]` | `azwikiner_test` F1 `[95% CI]` | `neg_test_fp` | `neg_test_fp_lc` |
|---|---|---|---|---:|
| `kaggle-xlmr-plain-s42-neg0` | `0.8819 [0.8629, 0.8999]` | `0.7607 [0.7334, 0.7882]` | `0.3184` | `0.2408` |
| `kaggle-xlmr-plain-s43-neg0` | `0.8917 [0.8739, 0.9083]` | `0.7617 [0.7342, 0.7878]` | `0.3714` | `0.2816` |
| `kaggle-xlmr-plain-s44-neg0` | `0.8811 [0.8627, 0.8982]` | `0.7614 [0.7337, 0.7889]` | `0.3510` | `0.2857` |
| `kaggle-xlmr-plain-s42-neg20` | `0.8707 [0.8521, 0.8888]` | `0.7698 [0.7419, 0.7949]` | `0.0122` | `0.0122` |
| `kaggle-xlmr-plain-s43-neg20` | `0.8835 [0.8656, 0.9013]` | `0.7707 [0.7427, 0.7954]` | `0.0163` | `0.0122` |
| `kaggle-xlmr-plain-s44-neg20` | `0.8703 [0.8508, 0.8888]` | `0.7517 [0.7238, 0.7773]` | `0.0204` | `0.0163` |

## 3. Paired Bootstrap on Silver WikiANN Test (`neg20 - neg0`)

| Seed | `Δ` (`neg20 - neg0`) | 95% bootstrap CI | `P(neg20 > neg0)` |
|---|---:|---|---:|
| 42 | `-0.0111` | `[-0.0233, +0.0001]` | `0.0270` |
| 43 | `-0.0082` | `[-0.0197, +0.0031]` | `0.0700` |
| 44 | `-0.0108` | `[-0.0201, -0.0012]` | `0.0090` |

Mixing 20% entity-free sentences costs ~1.0 F1 point on silver WikiANN test (because WikiANN never has empty sentences and penalizes conservative predictions on noisy silver spans), while **clean gold `azwikiner_test` F1 does not drop (`0.7641` vs `0.7613`)** and entity-free false positives fall **21×** (`34.7% → 1.6%`).

## 4. Limitations

- `az_negatives_*` consists of lowercase-heavy / easy entity-free sentences; sentences containing mid-sentence capitalized titles, acronyms, or quoted work titles still trigger higher FP rates until v2 hard-negative balancing (Report 07).
