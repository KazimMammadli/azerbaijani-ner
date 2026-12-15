import hashlib
import json

import pytest

from src.negatives import fp_rate, load_negative_sets, load_negatives, lowercase_filter, mix_negatives


def _sents(n, prefix):
    return [([f"{prefix}{i}"], ["O"]) for i in range(n)]


def test_load_negatives_reads_sentences(tmp_path):
    p = tmp_path / "n.jsonl"
    rows = [{"tokens": ["a", "b"], "tags": ["O", "O"], "source": "wiki", "id": "1"}]
    p.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    assert load_negatives(p) == [(["a", "b"], ["O", "O"])]


def test_load_negatives_rejects_entity_tags(tmp_path):
    p = tmp_path / "n.jsonl"
    p.write_text(json.dumps({"tokens": ["Bakı"], "tags": ["B-LOC"], "source": "wiki", "id": "1"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_negatives(p)


def test_lowercase_filter_drops_lowercase_first_token_spans():
    assert lowercase_filter(["Bakı", "hava", "yağışlı"], ["B-LOC", "B-LOC", "O"]) == ["B-LOC", "O", "O"]


def test_lowercase_filter_drops_whole_span_and_keeps_input():
    labs = ["B-ORG", "I-ORG", "O", "B-PER", "I-PER"]
    assert lowercase_filter(["şirkət", "Bakı", "x", "Əli", "ağa"], labs) == ["O", "O", "O", "B-PER", "I-PER"]
    assert labs[0] == "B-ORG"


def test_lowercase_filter_non_letters_and_azeri_capitals_kept():
    assert lowercase_filter(["İstanbul", "2020", "Ömər"], ["B-LOC", "B-ORG", "B-PER"]) == ["B-LOC", "B-ORG", "B-PER"]
    assert lowercase_filter(["ərazi"], ["B-LOC"]) == ["O"]


def test_lowercase_filter_length_mismatch():
    with pytest.raises(ValueError):
        lowercase_filter(["a"], ["O", "O"])


def test_fp_rate():
    assert fp_rate([["O", "O"], ["B-LOC", "O"], ["I-PER"], ["O"]]) == 0.5
    assert fp_rate([]) == 0.0


def test_mix_negatives_arithmetic():
    mixed = mix_negatives(_sents(9000, "t"), _sents(3000, "n"), 0.1)
    assert len(mixed) == 10000
    assert sum(1 for t, _ in mixed if t[0].startswith("n")) == 1000


def test_mix_negatives_ratio_zero_returns_train_unchanged():
    train = _sents(5, "t")
    assert mix_negatives(train, _sents(3, "n"), 0.0) == train


def test_mix_negatives_deterministic_and_seed_sensitive():
    tr, neg = _sents(100, "t"), _sents(50, "n")
    a, b = mix_negatives(tr, neg, 0.2, seed=1), mix_negatives(tr, neg, 0.2, seed=1)
    assert a == b and a != mix_negatives(tr, neg, 0.2, seed=2)
    assert a != tr + neg[:25]  # shuffled, not appended


def test_mix_negatives_no_duplicate_negatives():
    mixed = mix_negatives(_sents(80, "t"), _sents(50, "n"), 0.2)
    negs = [t[0] for t, _ in mixed if t[0].startswith("n")]
    assert len(negs) == len(set(negs)) == 20


def test_mix_negatives_errors():
    with pytest.raises(ValueError):
        mix_negatives(_sents(90, "t"), _sents(5, "n"), 0.1)
    for r in (-0.1, 1.0, 1.5):
        with pytest.raises(ValueError):
            mix_negatives(_sents(9, "t"), _sents(50, "n"), r)


def _write_neg_dir(d, pool, val, test):
    for name, sents in zip(("pool", "validation", "test"), (pool, val, test)):
        rows = [{"tokens": t, "tags": ["O"] * len(t), "source": "wiki", "id": f"{name}{i}"} for i, t in enumerate(sents)]
        (d / f"az_negatives_{name}.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def test_load_negative_sets_returns_sets_and_hashes(tmp_path):
    _write_neg_dir(tmp_path, [["a", "b"]], [["c"]], [["d"]])
    sets, shas = load_negative_sets(tmp_path, [(["Bakı"], ["B-LOC"])])
    assert set(sets) == set(shas) == {"pool", "validation", "test"}
    assert sets["pool"] == [(["a", "b"], ["O", "O"])]
    assert shas["pool"] == hashlib.sha256((tmp_path / "az_negatives_pool.jsonl").read_bytes()).hexdigest()


@pytest.mark.parametrize("pool,val,test", [
    ([["Çay", "var"]], [["çay", "VAR"]], [["x"]]),   # pool/validation, case-insensitive
    ([["a"]], [["b"]], [["A"]]),                       # pool/test
    ([["a"]], [["b"]], [["B"]]),                       # validation/test
])
def test_load_negative_sets_rejects_overlap(tmp_path, pool, val, test):
    _write_neg_dir(tmp_path, pool, val, test)
    with pytest.raises(ValueError, match="overlap"):
        load_negative_sets(tmp_path, [])


def test_load_negative_sets_rejects_overlap_with_wikiann_test(tmp_path):
    _write_neg_dir(tmp_path, [["a"]], [["b"]], [["c"]])
    with pytest.raises(ValueError, match="overlap"):
        load_negative_sets(tmp_path, [(["B"], ["B-LOC"])])
