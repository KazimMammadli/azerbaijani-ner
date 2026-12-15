# Azerbaijani NER Annotation Guidelines (v1)

Examples below are drawn from the WikiANN `az` and azWikiNER audits (`reports/01_data_audit.md`, `reports/04_azwikiner.md`). All object-language examples remain in Azerbaijani.

## 1. Tagging Scheme

- **Format:** IOB2 (`B-PER`, `I-PER`, `B-ORG`, `I-ORG`, `B-LOC`, `I-LOC`, `O`), plus `DATE` at the pipeline rule layer.
- **Token unit:** Whitespace- and punctuation-split word token (`src/text.py: tokenize`), not subword. Punctuation marks, quotation marks, and brackets are separate tokens.
- **No `MISC` tag:** Omitted to maintain schema compatibility with WikiANN `az` and the mapped azWikiNER splits. Out-of-scheme names (works of art, events, ethnonyms, languages, biological taxa) are tagged `O` in full (§3.7).

## 2. Entity Types

| Type | Definition | Positive examples (`+`) | Negative examples (`−`, tagged `O` or another type) |
|---|---|---|---|
| `PER` | Real, historical, fictional, or mythological person name (given name, surname, patronymic, pseudonym). | `İlham Əliyev`, `Nəcməddin Hüseyn oğlu Sadıkov`, `Zevs`, `Üzeyir Hacıbəyovun` | `Prezident` (title), `kapitan` (rank), `azərbaycanlılar` (ethnonym), `Münəccimbaşı` (office/role) |
| `ORG` | Organization, state body, company, political party, sports club, university, or musical group. Official legal-form suffixes attached to the name are included. | `Azərbaycan Respublikası Mədəniyyət və Turizm Nazirliyi`, `Bakı Dövlət Universiteti`, `PAŞA Bank ASC-nin`, `Linkin Park`, `NATO` | `Kilsə` (common noun), `Ərəb dili` (language), `Yezidilər` (ethnoreligious group), `Bonn kafedralı` (building → `LOC`) |
| `LOC` | Geographic or physical location: country, city, district, village, river, sea, mountain, street, building, monument, stadium, or historical state/polity. Generic geographic headwords (`rayonu`, `şəhəri`, `çayı`, `dənizi`) are included when attached to the proper name. | `Bakıda`, `Kəlbəcər rayonunda`, `Oxot dənizini`, `Bonn kafedralını`, `Qazax xanlığı`, `Tofiq Bəhramov adına Respublika Stadionu` | `paytaxt`, `kənd` (bare common nouns), `Hindistan kərgədanı` (species), `Etrusklar` (people) |
| `DATE` | Complete date, day + month, month expression, year, decade, or century, including attached case/ordinal suffixes. Handled by the deterministic extractor (`src/dates.py`). | `3 dekabr 2026`, `04.04.1995`, `2026-cı ildə`, `1990-cı illərdə`, `dekabr ayında`, `XIX əsrdə` | `dünən`, `bu gün` (deictic adverbs), `3 il` (duration), `2009 Avroviziya Mahnı Müsabiqəsi` (year embedded in an event name) |

## 3. Span Boundaries

### 3.1 Agglutinative case suffixes

Because labels are assigned at the word-token level, agglutinative suffixes and hyphenated case endings remain inside the entity token:
- `Bakıda` → `B-LOC`
- `Əliyevin` → `I-PER`
- `SOCAR-ın` → `B-ORG`
- `Kolizeydir` (copula suffix attached to the proper noun) → `B-LOC`

Stems are never split mid-word.

### 3.2 Multi-word names and nesting

Tag only the maximal outer span; nested entities are not annotated:
- `Bakı Dövlət Universiteti` → single `ORG` span (`Bakı` is not tagged separately as `LOC`).
- Adjacent **distinct** entities each start with `B-`: `Danimarka İsveç` → `B-LOC B-LOC`; `Azərbaycanın Kəlbəcər rayonunda` → `B-LOC` followed by `B-LOC I-LOC`.

### 3.3 Titles, roles, and honorifics

- **Preceding occupational titles, offices, and ranks** are excluded: `Prezident İlham Əliyev` → `İlham Əliyev` (`PER`); `səfir Vilayət Quliyev` → `Vilayət Quliyev` (`PER`).
- **Name-internal traditional honorifics and patronymic markers** (`bəy`, `xan`, `xanım`, `ağa`, `şah`, `sultan`, `oğlu`, `qızı`) that form part of the personal name are included: `Fətəli xan Xoyski`, `Qasım bəy Zakirin`, `Kösəm Sultan`, `Hacı Dadaş oğlu Xanməmmədov`.

### 3.4 Quotation marks, brackets, and parentheticals

Quotation marks (`"`, `'`, `«`, `»`) and parentheses are excluded from entity spans. Wikipedia-style parenthetical disambiguators are also excluded:
- `Müslüm Maqomayev ( bəstəkar )` → `Müslüm Maqomayev` (`PER`); `( bəstəkar )` is `O`.
- `İnçə ( Göyçay )` → `İnçə` (`LOC`) and `Göyçay` (`LOC`) as two separate spans; parentheses are `O`.

### 3.5 Generic geographic headwords

`Kür çayı`, `Kəlbəcər rayonu`, `Fin körfəzi`, `Şuşa şəhərində` → single `LOC` span including the geographic headword. Bare common nouns without a proper name (`rayon`, `çay`, `şəhər`, `kənd`) are `O`.

### 3.6 Abbreviations and legal forms

Acronyms take the type of their referent (`BDU`, `ADNSU`, `NATO`, `SOCAR` → `ORG`). Corporate legal-form suffixes (`ASC`, `QSC`, `MMC`, `İB`) directly following an organization name are included inside the `ORG` span (`Azərsu ASC`, `PAŞA Bank ASC-nin`).

### 3.7 Out-of-scheme names (`O`)

The following categories are tagged `O` in full (tokens inside them are not tagged separately):
- Works of art (films, books, albums, songs, series): `Collision Course`, `Leyla ilə Məcnun`, `«Xosrov və Şirin»`
- Events, tournaments, and holidays: `2009 Avroviziya Mahnı Müsabiqəsi`, `UEFA Çempionlar Liqası 1998/1999`, `Avropa Oyunları`, `Gənclər günü`
- Awards and Wikipedia list/redirect titles: `Azərbaycan baş nazirlərinin siyahısı`
- Ethnonyms and demonyms: `azərbaycanlılar`, `Yezidilər`, `Etrusklar`
- Languages and biological taxa: `Ərəb dili`, `Spathoglottis affinis`

## 4. Ambiguity and Precedence Rules

| Case | Decision | Example |
|---|---|---|
| Country/city name used metonymically for a government or team | `LOC` | `Azərbaycan müqaviləni imzaladı` → `Azərbaycan` (`LOC`) |
| Country/city name + explicit institutional headword | `ORG` (full span) | `Azərbaycan hökuməti`, `Almaniya milli futbol komandasının` |
| Organization name containing a place name | `ORG` (outer span) | `Azərbaycan Hava Yolları`, `Bakı Ali Neft Məktəbi` |
| Building, monument, cathedral, stadium (as physical site) | `LOC` | `Ağlama divarı`, `Çinili köşk`, `Bonn kafedralını` |
| Historical state, khanate, empire | `LOC` | `Qazax xanlığı`, `Elxanilər dövləti`, `Rusiya İmperiyası` |
| Mythological or fictional character | `PER` | `Zevs`, `Gilqameş`, `Hörümçək-adam` |

## 5. Differences from Silver WikiANN `az` Conventions

WikiANN labels were projected automatically from Wikipedia hyperlinks. Differences below reflect schema/projection conventions rather than model domain errors:

| Phenomenon | Silver WikiANN `az` | This guideline (and mapped azWikiNER) |
|---|---|---|
| Preceding titles/roles | Often merged into `PER` | Excluded (§3.3); internal honorifics kept |
| Events and competitions | Tagged `ORG` | `O` (§3.7) |
| Works of art (films, albums, series) | Tagged `ORG` (often with `( film , 1980 )`) | `O` (§3.7) |
| Buildings and monuments | Often tagged `ORG` | `LOC` (§4) |
| Historical states and khanates | Inconsistently `ORG` or `LOC` | `LOC` (§4) |
| Parenthetical disambiguators | Included inside span | Excluded (§3.4) |
| Ethnonyms | Tagged `ORG` or `LOC` | `O` (§3.7) |
| Geographic headwords (`rayonu`, `çayı`) | Included | Included (same) |
| Dates | `O` (no `DATE` tag) | `DATE` via `src/dates.py` |

## 6. Representative Edge Cases from the WikiANN Audit

| WikiANN span & label | Issue in WikiANN | Target label under v1 |
|---|---|---|
| `Collision Course` → `ORG` | Album title | `O` |
| `Yezidilər` → `ORG` | Ethnoreligious group | `O` |
| `Etrusklar` → `LOC` | Historical people | `O` |
| `Bonn kafedralını` → `ORG` | Building | `LOC` |
| `Ağlama divarı` → `ORG` | Monument | `LOC` |
| `Atropatenanın` → `ORG` | Historical region/polity | `LOC` |
| `Volqaboyunda` → `ORG` | Geographic region | `LOC` |
| `Üzeyir Hacıbəyovun` → `ORG` | Person misprojected as `ORG` | `PER` |
| `Münəccimbaşının` → `ORG` | Court office/role | `O` |
| `Kilsə` (sentence-initial) → `ORG` | Common noun | `O` |
| `İnçə ( Göyçay )` → single `LOC` | Parenthetical merged into span | `İnçə` (`LOC`), `Göyçay` (`LOC`) |
| `Müslüm Maqomayev ( bəstəkar )` → single `PER` | Disambiguator inside `PER` | `Müslüm Maqomayev` (`PER`) |
| `— 04.04.1995` → `O` | Date untagged | `04.04.1995` (`DATE`) |
