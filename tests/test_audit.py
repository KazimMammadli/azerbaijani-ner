from src.audit import (entity_overlap, exact_overlap, extract_spans, label_stats,
                       near_dup, template_overlap)


def test_extract_spans():
    assert extract_spans(["B-PER", "I-PER", "O", "B-LOC", "I-PER"]) == [
        ("PER", 0, 2), ("LOC", 3, 4), ("PER", 4, 5)]


def test_label_stats_counts_spans_not_tokens():
    st = label_stats([(["a", "b", "c"], ["B-ORG", "I-ORG", "O"])])
    assert st["label_counts"] == {"ORG": 1} and st["n_tokens"] == 3


def test_stats_handles_empty_sentence():
    assert label_stats([([], [])])["n_empty"] == 1


def test_exact_overlap_az_case():
    a = [(["İstanbul"], ["B-LOC"])]
    b = [(["istanbul"], ["O"])]
    assert exact_overlap(a, b) == [0]


def test_template_overlap_ignores_entity_surface():
    a = [(["Kəlbəcər", "rayonu"], ["B-LOC", "O"])]
    b = [(["Gəncə", "rayonu"], ["B-LOC", "O"])]
    assert template_overlap(a, b) == [0] and exact_overlap(a, b) == []


def test_template_overlap_type_matters():
    a = [(["X", "rayonu"], ["B-LOC", "O"])]
    b = [(["X", "rayonu"], ["B-ORG", "O"])]
    assert template_overlap(a, b) == []


def test_near_dup_threshold():
    a = [(list("abcdefghij"), ["O"] * 10)]
    b = [(list("abcdefghiz"), ["O"] * 10)]
    assert near_dup(a, b, 0.8)[0][:2] == (0, 0) and near_dup(a, b, 0.95) == []


def test_entity_overlap_exact_and_prefix():
    tr = [(["Bakı"], ["B-LOC"])]
    te = [(["Bakı"], ["B-LOC"]), (["Bakıda"], ["B-LOC"]), (["Gəncə"], ["B-LOC"])]
    r = entity_overlap(tr, te)
    assert r["ratio_exact"] == 1 / 3 and r["ratio_prefix"] == 2 / 3
