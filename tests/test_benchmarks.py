import importlib.util
import json
import os
from collections import Counter
from pathlib import Path

import pytest

from src.audit import exact_overlap, extract_spans, template_overlap
from src.data import read_conll
from src.negatives import load_negatives, sha256_file
from src.text import az_lower, tokenize

ROOT = Path(__file__).resolve().parent.parent
BENCH_DIR = ROOT / "data" / "benchmarks"
DOMAINS = ("news_official", "informal_lowercase", "allcaps_official", "hard_negatives")
VALID_TAGS = {"O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"}
QUOTE_BRACKETS = {'"', "'", "«", "»", "(", ")"}


def _load_builder():
    spec = importlib.util.spec_from_file_location(
        "build_generalization_bench", ROOT / "scripts" / "build_generalization_bench.py"
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _load_jsonl(path: Path) -> list[dict]:
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def _to_sentences(rows: list[dict]) -> list[tuple[list[str], list[str]]]:
    return [(r["tokens"], r["tags"]) for r in rows]


def _check_valid_iob2(tags: list[str]) -> None:
    prev_type = None
    for tag in tags:
        assert tag in VALID_TAGS
        if tag == "O":
            prev_type = None
        else:
            prefix, _, typ = tag.partition("-")
            if prefix == "I":
                assert prev_type == typ, f"orphan I- tag: {tags}"
            prev_type = typ


def test_parse_annotated_markup_and_quotes():
    builder = _load_builder()
    text, tokens, tags = builder.parse_annotated(
        'Sabah [PER: Əli Məmmədov] "[ORG: Qarabağ]" klubunda çıxış edəcək.'
    )
    assert text == 'Sabah Əli Məmmədov "Qarabağ" klubunda çıxış edəcək.'
    assert tokens == tokenize(text)
    assert tags == ["O", "B-PER", "I-PER", "O", "B-ORG", "O", "O", "O", "O", "O"]

    with pytest.raises(ValueError):
        builder.parse_annotated('[ORG: "Qarabağ"] klubu.')


@pytest.mark.parametrize("split", ["val", "test"])
def test_benchmark_split_structure_and_domains(split: str):
    path = BENCH_DIR / f"generalization_{split}.jsonl"
    assert path.exists(), f"missing {path}"
    rows = _load_jsonl(path)
    assert len(rows) == 100

    domain_counts = Counter(r["domain"] for r in rows)
    assert set(domain_counts) == set(DOMAINS)
    for dom in DOMAINS:
        assert domain_counts[dom] == 25

    for r in rows:
        assert r["split"] == split
        assert isinstance(r["id"], str) and r["id"]
        assert r["tokens"] == tokenize(r["text"])
        assert len(r["tokens"]) == len(r["tags"]) > 0
        _check_valid_iob2(r["tags"])
        for typ, s, e in extract_spans(r["tags"]):
            assert typ in {"PER", "ORG", "LOC"}
            for tok in r["tokens"][s:e]:
                assert tok not in QUOTE_BRACKETS, f"quote/bracket inside entity in {r['id']}"

    news = [r for r in rows if r["domain"] == "news_official"]
    news_spans = [sp for r in news for sp in extract_spans(r["tags"])]
    assert {"PER", "ORG", "LOC"}.issubset({sp[0] for sp in news_spans})
    assert any(sp[0] == "ORG" and (sp[2] - sp[1]) >= 2 for sp in news_spans)

    informal = [r for r in rows if r["domain"] == "informal_lowercase"]
    for r in informal:
        assert r["text"] == az_lower(r["text"])
        assert all(tok == az_lower(tok) for tok in r["tokens"])
    inf_types = {sp[0] for r in informal for sp in extract_spans(r["tags"])}
    assert inf_types == {"PER", "ORG", "LOC"}

    allcaps = [r for r in rows if r["domain"] == "allcaps_official"]
    for r in allcaps:
        assert not any(c.islower() for c in r["text"]), f"lowercase char in {r['id']}: {r['text']}"
    with_ents = sum(1 for r in allcaps if extract_spans(r["tags"]))
    without_ents = sum(1 for r in allcaps if all(t == "O" for t in r["tags"]))
    assert with_ents == 15 and without_ents == 10

    hard_neg = [r for r in rows if r["domain"] == "hard_negatives"]
    mid_cap_or_quote = 0
    for r in hard_neg:
        assert all(t == "O" for t in r["tags"]), f"entity found in hard_negative {r['id']}"
        has_mid_cap = any(c.isupper() for c in r["text"][1:])
        has_quote = any(q in r["text"] for q in ('"', "'", "«", "»"))
        if has_mid_cap or has_quote:
            mid_cap_or_quote += 1
    assert mid_cap_or_quote >= 20


def test_benchmark_no_internal_or_cross_split_leakage():
    val_rows = _load_jsonl(BENCH_DIR / "generalization_val.jsonl")
    test_rows = _load_jsonl(BENCH_DIR / "generalization_test.jsonl")
    val_sents = _to_sentences(val_rows)
    test_sents = _to_sentences(test_rows)

    assert exact_overlap(val_sents, test_sents) == []
    assert template_overlap(val_sents, test_sents) == []

    for sents in (val_sents, test_sents):
        for i, s in enumerate(sents):
            others = sents[:i] + sents[i + 1 :]
            assert exact_overlap([s], others) == []
            assert template_overlap([s], others) == []


def test_benchmark_no_leakage_against_resplit_and_negatives():
    val_sents = _to_sentences(_load_jsonl(BENCH_DIR / "generalization_val.jsonl"))
    test_sents = _to_sentences(_load_jsonl(BENCH_DIR / "generalization_test.jsonl"))
    all_bench = val_sents + test_sents

    resplit_dir = ROOT / "data" / "resplit"
    for name in ("train_gold.conll", "val_gold.conll", "test_gold.conll"):
        p = resplit_dir / name
        if p.exists():
            assert exact_overlap(all_bench, read_conll(p)) == [], f"overlap with {name}"

    neg_dir = Path(os.environ.get("AZ_NEGATIVES_DIR", str(ROOT / "data" / "negatives")))
    for name in ("az_negatives_pool.jsonl", "az_negatives_validation.jsonl", "az_negatives_test.jsonl"):
        p = neg_dir / name
        if p.exists():
            assert exact_overlap(all_bench, load_negatives(p)) == [], f"overlap with {name}"


def test_benchmark_manifest_hashes_and_counts():
    manifest_path = BENCH_DIR / "MANIFEST.json"
    assert manifest_path.exists()
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for split in ("val", "test"):
        fname = f"generalization_{split}.jsonl"
        fpath = BENCH_DIR / fname
        entry = manifest["files"][fname]
        assert entry["sha256"] == sha256_file(fpath)

        rows = _load_jsonl(fpath)
        assert entry["n_sents"] == len(rows) == 100
        assert entry["domains"] == dict(Counter(r["domain"] for r in rows))
        ent_counts = Counter(sp[0] for r in rows for sp in extract_spans(r["tags"]))
        assert entry["entity_counts"] == dict(ent_counts)
