# Report 04: Human-Corrected `azWikiNER` (Gold) vs `WikiANN az` (Silver)

Source script: `notebooks/05_azwikiner.py` (`PYTHONPATH=. python notebooks/05_azwikiner.py`), backed by `src/azwikiner.py`. `azWikiNER` v1.0.0 (`doi:10.5281/zenodo.22019336`, CC BY-SA 4.0) is placed locally under `data/external/` and is not redistributed in git.

`azWikiNER` re-annotates Azerbaijani Wikipedia segments across 16 categories (`CARDINAL`, `EVENT`, `FAC`, `GPE`, `LOC`, `MONEY`, `NORP`, `ORDINAL`, `ORG`, `PER`, `PERCENT`, `PROD`, `QUANTITY`, `TIME`, `WORK_OF_ART`, `TITLE`). To align with our 3-type neural schema (`src/azwikiner.py: TYPE_MAP`): `PER`, `ORG`, and `LOC` keep their labels, `GPE` and `FAC` map to `LOC`, and all remaining categories map to `O` at the span level (preserving `B-` boundaries between adjacent spans).

## 1. Mapped `azWikiNER` Split Sizes

| Split | Sentences | `PER` spans | `ORG` spans | `LOC` spans |
|---|---:|---:|---:|---:|
| `train` | 13,483 | 4,546 | 1,964 | 13,867 |
| `dev` | 1,639 | 574 | 210 | 1,657 |
| `test` | 1,618 | 519 | 248 | 1,660 |

## 2. Cross-Split Overlap Matrix (`azWikiNER` vs `WikiANN az`)

Exact sentence matches (`az_lower` normalized token sequence):

| `azWikiNER` \ `WikiANN` | `train` (`10,000`) | `validation` (`1,000`) | `test` (`1,000`) |
|---|---:|---:|---:|
| `train` (`13,483`) | 6,296 | 703 | 699 |
| `dev` (`1,639`) | 785 | 71 | 68 |
| `test` (`1,618`) | 782 | 83 | 97 |

- `908 / 1,000` WikiANN `test` sentences appear somewhere in `azWikiNER` (`9,019 / 10,000` for WikiANN `train`; `902 / 1,000` for WikiANN `validation`).
- All `908 / 908` matched test sentences have character-identical tokens (`0` tokenization differences; `0` multi-match ambiguity in `azWikiNER`).
- **Critical split mismatch:** `azWikiNER`'s published `train/dev/test` splits do **not** align with WikiANN's splits — `782 + 83 = 865` of `azWikiNER`'s `1,618` test sentences sit inside WikiANN `train` or `validation`. A model trained on WikiANN `train` therefore cannot be evaluated directly on raw `azWikiNER test` without filtering (Section 5) or full re-splitting (Report 06).

## 3. Silver vs Gold Agreement on the 908 Matched WikiANN Test Sentences

Treating mapped `azWikiNER` as gold and `WikiANN az` as predicted labels measures the label noise of the WikiANN test benchmark itself:

- **Overall strict span F1 (gold = `azWikiNER`, silver = `WikiANN`):** **80.5%** (Precision `82.2%`, Recall `79.0%`). Labels differ on **287 / 908 (31.6%)** sentences.

| Entity type | Precision (%) | Recall (%) | F1 (%) | Gold spans |
|---|---:|---:|---:|---:|
| `LOC` | 88.6 | 74.2 | 80.8 | 609 |
| `ORG` | **60.3** | 85.6 | **70.7** | 216 |
| `PER` | 91.1 | 82.4 | 86.5 | 425 |

Span-level error breakdown (`1,250` gold spans total):

| `correct` | `wrong_type` | `boundary` | `boundary_and_type` | `missed` | `spurious` |
|---:|---:|---:|---:|---:|---:|
| 987 | 57 | 58 | 15 | 133 | 113 |

10 random disagreements (`seed=42`):
- WikiANN `test #25`: `Üzeyir Hacıbəyovun anadan olmasının 110 illiyinə həsr olunmuşdur .` — **gold:** `PER: Üzeyir Hacıbəyovun`; **silver:** `ORG: Üzeyir Hacıbəyovun`.
- WikiANN `test #125`: `Burada Osirisin qiyamət məhkəməsi firon divanının tam oxşarı kimi qeyd olunmuşdur .` — **gold:** `PER: Osirisin`; **silver:** `ORG: Osirisin`.
- WikiANN `test #150`: `Aechmea mutica '' L.B .` — **gold:** none; **silver:** `LOC: Aechmea mutica`.
- WikiANN `test #167`: `2009 Avroviziya Mahnı Müsabiqəsində Estoniyanı `` Rändajad '' mahnısı ilə təmsil etmişdir .` — **gold:** `LOC: Estoniyanı`; **silver:** `ORG: 2009 Avroviziya Mahnı Müsabiqəsində`, `LOC: Estoniyanı`, `ORG: Rändajad`.
- WikiANN `test #223`: `Kompleks Azərbaycanın qədim tarixi-mədəniyyət abidələrindən olan Çıraqqalanın yanında , sıldırım qayanın altında yerləşir .` — **gold:** `LOC: Azərbaycanın`, `LOC: Çıraqqalanın`; **silver:** `LOC: Azərbaycanın`, `ORG: Çıraqqalanın`.
- WikiANN `test #416`: `Bundan başqa Səlimə Rumeli'dən istədiyi Səməndirə Sancağı verilmiş , bununla birlikdə bu sancağa Alacahisar və İzvorvik sancaqları da əlavə edilmişdir .` — **gold:** `PER: Səlimə`, `LOC: Rumeli'dən`, `LOC: Səməndirə Sancağı`, `LOC: Alacahisar`, `LOC: İzvorvik`; **silver:** `PER: Səlimə`.
- WikiANN `test #453`: `Aechmea maasii '' Gouda & W. Till` — **gold:** none; **silver:** `LOC: Aechmea maasii`.
- WikiANN `test #496`: `Аzərbаycаndа ilk prоfessiоnаl xоr mədəniyyətinin bаnisi dаhi Üzeyir Hacıbəyov оlub .` — **gold:** `LOC: Аzərbаycаndа`, `PER: Üzeyir Hacıbəyov`; **silver:** `ORG: Üzeyir Hacıbəyov` (mixed Latin-Cyrillic `Аzərbаycаndа` missed by WikiANN).
- WikiANN `test #773`: `Sərnişinlərdən gəminin uzaq diyara – Həştərxana gedəcəyini bilincə isə ağlamağa başlayır .` — **gold:** `LOC: uzaq diyara`, `LOC: Həştərxana`; **silver:** `LOC: Həştərxana`.
- WikiANN `test #980`: `' '' Krasnokamsk '' ' — Rusiya Federasiyasında yerləşən şəhər Perm diyarına daxildir` — **gold:** `LOC: Krasnokamsk`, `LOC: Rusiya Federasiyasında`, `LOC: Perm diyarına`; **silver:** `LOC: Rusiya Federasiyasında`, `LOC: Perm diyarına`.

## 4. Re-Scoring WikiANN-Trained Predictions Against Silver vs Gold

Strict F1 (%) with 95% sentence bootstrap CIs (`1,000` resamples, `seed=42`) on the same 908 sentences (`xlmr_dev_s42` = single-seed `xlm-roberta-base` trained on WikiANN `train`; `dict_wikiann_train` = exact-match `DictTagger`):

| System | F1 vs Silver `[95% CI]` | F1 vs Gold `[95% CI]` | Predicted spans | Match Gold only (model right, silver wrong) | Match Silver only (copied silver noise) | Match both | Match neither |
|---|---|---|---|---:|---:|---:|---:|
| `xlmr_dev_s42` | `87.9 [85.8, 89.8]` | **`77.0 [74.5, 79.2]`** | 1,237 | 42 | **157** | 915 | 123 |
| `dict_wikiann_train` | `63.5 [60.7, 66.2]` | **`53.5 [50.6, 56.5]`** | 1,052 | 11 | **110** | 605 | 326 |

Reference: silver labels scored against gold achieve `80.5 [78.4, 82.4]`.

`xlm-roberta-base` trained on WikiANN drops **10.9 F1 points** when scored against gold instead of silver (`87.9% → 77.0%`, non-overlapping CIs), matching silver-only spans nearly 4× as often as gold-only spans (`157` vs `42`).

## 5. Filtered Clean `azWikiNER` Test Subset (for WikiANN-Trained Models)

Removing all sentences from `azWikiNER test` (`1,618`) that overlap with WikiANN `train + validation` (`854` exact matches + `146` additional template duplicates = `1,000` removed) leaves **618** leak-free gold test sentences (`PER 132`, `ORG 45`, `LOC 857` spans; `src/azwikiner.py: clean_test`), used as `azwikiner_test` in the WikiANN baseline tables.

## 6. Caveats

1. **Unverified `GPE` in `azWikiNER`:** As documented in the `azWikiNER` v1.0.0 release notes, `GPE` (`14,001` corpus spans), numeric/quantity types, and `WORK_OF_ART` were added by a zero-shot DeepPavlov OntoNotes pass with rule merging and spot checks rather than span-by-span human verification. Because `GPE` maps to `LOC`, `LOC` scores are not purely human-verified gold; `PER` and `ORG` carry the strongest human-gold guarantee.
2. **Schema vs annotation error:** Part of the `19.5`-point gap between silver and gold reflects convention differences (`FAC/GPE → LOC`, `TITLE/NORP/EVENT/WORK_OF_ART → O` vs WikiANN link projection), so `19.5%` is an upper bound on pure projection noise.
3. **Exact-token matching:** Matching uses normalized token sequences (`az_lower`); re-tokenized or edited sentences are not paired.
