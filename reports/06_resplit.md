# Report 06: Leak-Free Group Re-Split & Controlled Silver-vs-Gold Experiment

Code: `src/resplit.py`, `src/train.py`, `src/metrics.py`. Pre-registration: [`reports/06_resplit_prereg.md`](06_resplit_prereg.md). Split checksums and cluster assignments are tracked in `data/resplit/MANIFEST.json` and `data/resplit/groups.json` (derived `*.conll` text files are gitignored under CC BY-SA 4.0 hygiene).

## 1. Unified Corpus and WikiANN Matching

All three splits of `azWikiNER` v1.0.0 (`train` 13,483 + `dev` 1,639 + `test` 1,618 = **16,740** sentences) were mapped via `TYPE_MAP` (`PER/ORG/LOC`; `GPE/FAC → LOC`; others `→ O`) and matched by normalized token sequence (`az_lower`, `src/audit.py: _key`) against WikiANN `az` (`train`, `validation`, `test`):

- **Total `azWikiNER` pool:** `16,740` sentences (`PER 5,639`, `ORG 2,422`, `LOC 17,184` spans; `1,356` entity-free sentences).
- **Matched to WikiANN:** `9,360 / 16,740` (**55.9%**); gold-only unmatched: `7,380` (**44.1%**).
- **Token identity:** `9,359 / 9,360` matched pairs have character-identical tokens; `1` pair differs only in casing (`Siyasi Şurasının` vs `siyasi şurasının`, also the sole exact duplicate pair inside `azWikiNER`). `492` sentences appear multiple times in WikiANN, with **0** silver label conflicts.
- **Silver vs gold inside the new `train_matched` subset (`7,488` sentences):**
  - Labels differ on `2,301 / 7,488` (**30.7%**) sentences;
  - Silver micro span F1 against gold: **82.5%** (`PER 89.3%`, `ORG 68.2%`, `LOC 83.5%`);
  - Gold subset has `614` entity-free sentences (after out-of-scheme types map to `O`) vs `0` in silver.

## 2. Union-Find Clustering and Trivial-Template Cap (`K = 100`)

Two sentences are merged into the same group if any of three relations holds:
1. Exact normalized token duplicate (`_key`): `1` link.
2. Near-duplicate (`token Jaccard >= 0.8`, `src/audit.py: near_dup`): `3,597` pairs.
3. Identical delexicalized gold template (`_template`, for templates occurring `<= K` times): `1,816` links.

### Natural frequency gap justifying `K = 100`

Across `12,571` unique templates in the corpus, template frequency exhibits a wide natural gap between **69** and **152**: exactly **9** trivial stub/geography templates appear `152–380` times (`2,362` sentences, `14.1%`), and the next largest template has `69` sentences. Any `K ∈ [69, 151]` caps the exact same 9 templates (so they link only via exact or near-duplicate edges rather than collapsing unrelated single-entity stubs into one mega-cluster):

| Capped template (`freq > 100`) | Corpus count | `val` count | `test` count |
|---|---:|---:|---:|
| `<ORG>` | 380 | 46 | 48 |
| `<PER>` | 355 | 48 | 38 |
| `' '' <LOC> '' '` | 341 | 19 | 26 |
| `<LOC> ( <LOC> ) — <LOC> <LOC> kənd .` | 341 | 2 | 0 |
| `şəhristanın inzibati mərkəzi <LOC> şəhəridir .` | 245 | 14 | 13 |
| `<LOC>` | 201 | 15 | 14 |
| `' '' <LOC> '' ' — <LOC> yerləşən şəhər <LOC> daxildir` | 187 | 11 | 19 |
| `' '' <PER> '' '` | 160 | 20 | 15 |
| `<LOC> ( <LOC> )` | 152 | 26 | 21 |

*(Note: `330 / 341` sentences of `<LOC> ( <LOC> ) — <LOC> <LOC> kənd .` still merge via `near_dup >= 0.8` into Cluster #80 of size 331, leaving `0` sentences of that template in `test`.)*

Total clusters formed: **`14,266`** (`13,736` singletons, `286` pairs, `146` size 3–5, `49` size 6–10, `49` size >10).

## 3. Stratified 80/10/10 Group Split (`seed = 42`)

Groups are shuffled with `seed=42`, sorted stably by descending size, and assigned greedily (`src/resplit.py: stratified_group_split`) to minimize size-weighted normalized chi-squared deviation across 6 counts (sentences, `PER`, `ORG`, `LOC`, entity-free sentences, WikiANN-matched sentences):

| Split | Sentences (%) | Groups | `PER` (%) | `ORG` (%) | `LOC` (%) | Entity-free (%) | Matched (%) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `train` | 13,387 (80.0%) | 11,410 | 4,512 (80.0%) | 1,938 (80.0%) | 13,750 (80.0%) | 1,084 (79.9%) | 7,488 (80.0%) |
| `val` | 1,676 (10.0%) | 1,428 | 563 (10.0%) | 242 (10.0%) | 1,718 (10.0%) | 136 (10.0%) | 936 (10.0%) |
| `test` | 1,677 (10.0%) | 1,428 | 564 (10.0%) | 242 (10.0%) | 1,716 (10.0%) | 136 (10.0%) | 936 (10.0%) |

Checksums (`data/resplit/MANIFEST.json`):
- `train_gold.conll` (`13,387`): `f79d6184fead...`
- `train_matched_gold.conll` (`7,488`): `f1dea7396670...`
- `train_matched_silver.conll` (`7,488`): `306912ef0208...`
- `val_gold.conll` (`1,676`): `b903a9057155...`
- `test_gold.conll` (`1,677`, gold-only): `a11c78d80b68...`
- `groups.json`: `c6570dcd57ba...`

## 4. Leakage Verification (`tests/test_resplit.py`)

| Leakage check | `val` vs `train` | `test` vs `train` | `test` vs `val` |
|---|---:|---:|---:|
| Cross-split group overlap | **0** | **0** | **0** |
| Exact sentence overlap (`exact_overlap`) | **0** | **0** | **0** |
| Near-duplicate overlap (`Jaccard >= 0.8`) | **0** | **0** | **0** |
| Uncapped template overlap (`freq <= 100`) | **0** | **0** | **0** |
| Capped trivial-template overlap (`freq > 100`) | 201 (12.0%) | 194 (11.6%) | 194 (11.6%) |

Seen entity surface overlap (entity names naturally recur across distinct Wikipedia articles while sentences do not): `test` vs `train` = `1,395 / 2,522` exact (`55.3%`), `1,728 / 2,522` stem-prefix (`68.5%`). Exact overlap between all `azWikiNER` sentences and `az_negatives_{pool,validation,test}.jsonl` = **0**.

## 5. Experimental Results (`test_gold.conll`, 1,677 sentences / 1,428 groups)

### 5.1 Main 3-seed comparison (`mean ± std`, seeds `42, 43, 44`)

| Arm | Strict Micro F1 | `PER` F1 | `ORG` F1 | `LOC` F1 | Seen Recall | Unseen Recall | `neg_test_fp` | `neg_test_fp_lc` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `A` (matched silver, 7,488) | `0.7914 ± 0.0034` | `0.8671 ± 0.0113` | `0.6270 ± 0.0101` | `0.8036 ± 0.0024` | `0.9387 ± 0.0028` | `0.6211 ± 0.0059` | `0.2680 ± 0.0811` | `0.2163 ± 0.0566` |
| `B` (matched gold, 7,488) | `0.8949 ± 0.0041` | `0.9122 ± 0.0055` | `0.7388 ± 0.0029` | `0.9150 ± 0.0025` | `0.9584 ± 0.0042` | `0.8555 ± 0.0045` | `0.0231 ± 0.0103` | `0.0177 ± 0.0085` |
| `C` (full gold, 13,387) | **`0.9068 ± 0.0033`** | **`0.9183 ± 0.0028`** | **`0.7463 ± 0.0079`** | **`0.9284 ± 0.0030`** | **`0.9644 ± 0.0064`** | **`0.8560 ± 0.0058`** | `0.0231 ± 0.0047` | `0.0190 ± 0.0047` |
| `C+neg` (full gold + 3,000 neg) | `0.9028 ± 0.0054` | `0.9107 ± 0.0095` | `0.7316 ± 0.0062` | `0.9267 ± 0.0040` | `0.9608 ± 0.0035` | `0.8462 ± 0.0151` | **`0.0041 ± 0.0041`** | **`0.0014 ± 0.0024`** |

Per-seed `test_gold.conll` F1 with 95% cluster bootstrap CIs (`1,000` group resamples, `seed=42`):

| Arm | Seed 42 `[95% cluster CI]` | Seed 43 `[95% cluster CI]` | Seed 44 `[95% cluster CI]` |
|---|---|---|---|
| `A` | `0.7877 [0.7661, 0.8121]` | `0.7925 [0.7702, 0.8163]` | `0.7942 [0.7715, 0.8174]` |
| `B` | `0.8994 [0.8722, 0.9222]` | `0.8914 [0.8670, 0.9115]` | `0.8937 [0.8668, 0.9171]` |
| `C` | `0.9077 [0.8839, 0.9278]` | `0.9031 [0.8791, 0.9248]` | `0.9095 [0.8874, 0.9282]` |
| `C+neg` | `0.8966 [0.8675, 0.9223]` | `0.9050 [0.8820, 0.9257]` | `0.9068 [0.8829, 0.9273]` |

### 5.2 Paired cluster bootstrap comparisons (`1,000` group resamples, `seed=42`)

| Comparison | Seed 42 `Δ [95% cluster CI]` (`p`) | Seed 43 `Δ [95% cluster CI]` (`p`) | Seed 44 `Δ [95% cluster CI]` (`p`) |
|---|---|---|---|
| **`B vs A`** (labels only) | **`+0.1118 [+0.0734, +0.1450]` (`1.000`)** | **`+0.0990 [+0.0655, +0.1297]` (`1.000`)** | **`+0.0995 [+0.0634, +0.1327]` (`1.000`)** |
| **`C vs B`** (data volume) | **`+0.0083 [+0.0009, +0.0181]` (`0.986`)** | **`+0.0117 [+0.0020, +0.0199]` (`0.986`)** | **`+0.0158 [+0.0071, +0.0263]` (`1.000`)** |
| `C+neg vs C` (negatives) | `-0.0111 [-0.0214, -0.0025]` (`0.006`) | `+0.0019 [-0.0055, +0.0099]` (`0.701`) | `-0.0027 [-0.0100, +0.0041]` (`0.216`) |

### 5.3 Span error breakdown (3-seed mean; `2,522` gold spans)

| Arm | `correct` | `wrong_type` | `boundary` | `boundary_and_type` | `missed` | `spurious` |
|---|---:|---:|---:|---:|---:|---:|
| `A` | 1,932.7 | 77.0 | 148.0 | 36.0 | **328.3** | **186.7** |
| `B` | 2,286.3 | 66.3 | 89.0 | 17.7 | 62.7 | 112.0 |
| `C` | 2,310.0 | 60.3 | 75.3 | 17.0 | 59.3 | 97.3 |
| `C+neg` | 2,294.0 | 62.3 | 76.7 | 18.0 | 71.0 | 92.3 |

### 5.4 Sensitivity check (excluding the 194 capped-template sentences; `1,483` sentences left)

- `Arm A`: `0.7958 ± 0.0021` · `Arm B`: `0.8917 ± 0.0036` · `Arm C`: `0.9040 ± 0.0038` · `Arm C+neg`: `0.8994 ± 0.0037`.
- Paired `B vs A` remains `+0.0919` to `+0.1022` (all 95% CIs strictly positive); `C vs B` remains `+0.0101` to `+0.0154` (all 95% CIs strictly positive).

## 6. Conclusions and v1 Selection

- **H1 confirmed (`+10.3` F1 from label quality alone):** Fixing label noise on the identical `7,488` sentences raises F1 from `0.7914` to `0.8949`, driven by unseen-entity recall (`0.6211 → 0.8555`), `ORG` (`0.6270 → 0.7388`), and `PER` (`0.8671 → 0.9122`), confirming the gain is not an artifact of zero-shot `GPE → LOC` tags.
- **H2 confirmed (`+1.2` F1 from nearly doubling gold sentences):** Adding the `5,899` unmatched gold sentences raises F1 from `0.8949` to `0.9068` — nearly an order of magnitude smaller than the label-quality gain.
- **v1 validation winner:** On `val_gold.conll`, `C+neg` (`mean val_f1 = 0.9092` vs `C` `0.9118`, difference `0.0026 < 0.01` floor) achieved the lowest `neg_val_fp` (`0.0163`), and its top validation seed **`seed=44`** (`kaggle-resplit-armCneg-s44`, `val_f1 = 0.9126`, run ID `f03e226fe82244e3a6a3711e04e82286`) became the v1 reference checkpoint (`models/final/az-ner-xlmr-v1/`).
