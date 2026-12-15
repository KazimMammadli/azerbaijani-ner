# Report 01: WikiANN `az` Data & Leakage Audit

Source script: `notebooks/01_audit.py` (`PYTHONPATH=. python notebooks/01_audit.py`), backed by `src/audit.py`. Every number below is deterministic and reproducible from `unimelb-nlp/wikiann` (`az`).

## 1. Split Sizes and Label Balance

| Split | Sentences | Tokens | `PER` | `ORG` | `LOC` | Mean sentence length (tokens) | Mean entity length (tokens) |
|---|---:|---:|---:|---:|---:|---:|---:|
| `train` | 10,000 | 85,987 | 3,789 | 3,636 | 5,500 | 8.6 | 2.26 |
| `validation` | 1,000 | 8,866 | 392 | 360 | 569 | 8.9 | 2.28 |
| `test` | 1,000 | 8,755 | 402 | 372 | 520 | 8.8 | 2.29 |

- **Zero empty or entity-free sentences:** Every single sentence in `train`, `validation`, and `test` contains at least one entity (`0 / 12,000` entity-free sentences). Models trained exclusively on WikiANN therefore learn a strong prior to hallucinate entities on ordinary entity-free prose.
- **Class balance:** Moderate across entity types (`LOC` is largest); the main imbalance is between `O` tokens and entity tokens.
- **No `DATE` tag.** Sentences containing Cyrillic schwa `ә` (`U+04D9`): `16` in `train`, `2` in `test` (normalized by `src.text.normalize`).

## 2. Train → Validation / Test Leakage

| Overlap check (`train` → target split) | `validation` (`1,000`) | `test` (`1,000`) |
|---|---:|---:|
| Exact duplicate sentence (`az_lower` token sequence) | 190 (**19.0%**) | 191 (**19.1%**) |
| Delexicalized template duplicate (entity spans replaced by `<TYPE>`) | 410 (**41.0%**) | 440 (**44.0%**) |
| Near-duplicate (`Jaccard >= 0.9`) | 190 | 191 |
| Test/val entity surface seen identically in `train` | 57.1% | 58.8% |
| Entity seen identically or as stem prefix in `train` (inflected forms) | 67.3% | 68.7% |

- `train` also contains `1,380` internal duplicate sentences.
- **Implication:** Standard WikiANN `az` test F1 rewards memorization of repeated sentences and Wikipedia stub templates. Evaluation on WikiANN must therefore report three numbers separately: full test F1, deduplicated test F1 (exact + template duplicates removed), and recall on unseen entities (`src/evaluate.py: evaluate_on`).
- Because `validation` also has 19.0% exact duplicates with `train`, checkpoint selection on raw WikiANN validation favors memorization.

## 3. Nature of the Source Labels (Silver Link Projection)

WikiANN `az` consists of short Wikipedia excerpts, list items, and redirect stubs whose labels were projected automatically from Wikipedia hyperlinks (**silver** annotations, not human-labeled). Because the test split comes from the same automatic projection, silver label errors cap achievable F1 and reward models that copy projection mistakes.

Representative errors observed directly in WikiANN `az`:
- `Afaq Bəşir qızı Səfərova — 03.02.1993`: `qızı` included inside `PER`; date left `O`.
- `Kapitan` tagged `ORG` (military rank).
- `dirilmədə` tagged `ORG` (common verbal noun misprojected from a link).
- `Nəşta bəxşində`: `Nəşta` tagged `O` in one sentence while identical neighbors tag it `LOC`.
- Parenthetical disambiguators merged into entity spans (`Qobustan ( şəhər )` → single `LOC`; `Müslüm Maqomayev ( bəstəkar )` → single `PER`).
- Works of art, tournaments, buildings, ethnonyms, and biological species tagged `ORG` or `LOC` (`Collision Course`, `2009 Avroviziya Mahnı Müsabiqəsi`, `Bonn kafedralını`, `Yezidilər`, `Aechmea mutica`).
- Redirect prefixes (`İSTİQAMƏTLƏNDİRMƏ ...`) and occasional Russian bibliographic lines (`С. И. Юткевич ; Редкол .`).

A quantitative silver-vs-gold measurement across 908 matched test sentences against human-corrected `azWikiNER` is reported in [`reports/04_azwikiner.md`](04_azwikiner.md).

## 4. Survey of Other Public Azerbaijani NER Datasets

| Dataset (Hugging Face / Zenodo) | Size | Schema | Licence | Assessment |
|---|---:|---|---|---|
| `azWikiNER` v1.0.0 (Zenodo `10.5281/zenodo.22019336`) | 16,740 sentences (`train`/`dev`/`test`) | 16 IOB2 types (`PER`, `ORG`, `LOC`, `GPE`, `FAC`, `TITLE`, etc.) | CC BY-SA 4.0 | Human-corrected re-annotation of WikiANN `az` (`GPE` and numeric types added via zero-shot pass). Selected as primary gold corpus from Report 04 onward. |
| `LocalDoc/azerbaijani-ner-dataset` | 99,545 sentences (`train` only) | ~25 numeric tag IDs without `B-/I-` prefix distinction | CC BY-NC 4.0 (conflicting card metadata) | Unclear provenance and non-IOB2 tagset; excluded. |
| `LocalDoc/pii_ner_azerbaijani` / `_extended` | 120,634 / 530,913 rows | Character-offset PII masks (`GIVENNAME`, `TELEPHONENUM`, etc.) on `translated_text` | CC BY 4.0 | Machine-translated PII corpus rather than native general NER; not used here. |
