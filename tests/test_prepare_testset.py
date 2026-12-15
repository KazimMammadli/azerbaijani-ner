import json

import pytest

from src.data import read_conll
from src.prepare_testset import labelstudio_to_conll, select, split_sentences


def test_split_keeps_abbreviations_and_numbers():
    t = "Prof. Əliyev 3.5 mln. AZN ayırdı. Sonra getdi."
    assert split_sentences(t) == ["Prof. Əliyev 3.5 mln. AZN ayırdı.", "Sonra getdi."]


def test_split_case_insensitive_abbrev():
    assert split_sentences("PROF. Əliyev gəldi. Getdi.") == ["PROF. Əliyev gəldi.", "Getdi."]


def test_select_deterministic_balanced_and_labelled():
    c = [{"text": f"cümlə {i} " + "söz " * 6, "domain": "news" if i % 2 else "gov", "source": "s"} for i in range(200)]
    a, b = select(c, 50), select(c, 50)
    assert a == b and len(a) == 50
    assert sum(x["subset"] == "challenge" for x in a) == 10
    rnd = [x for x in a if x["subset"] == "random"]
    assert abs(sum(x["domain"] == "news" for x in rnd) - len(rnd) / 2) <= 1


def test_select_drops_duplicates_and_length_outliers():
    c = [{"text": "Qısa.", "domain": "a", "source": "s"}] + \
        [{"text": "eyni cümlə burada var ki", "domain": "a", "source": "s"}] * 5
    assert len(select(c, 10)) == 1


def test_select_challenge_prefers_dense_sentences():
    plain = [{"text": f"bu sadə cümlə nömrə {i} burada", "domain": "a", "source": "s"} for i in range(30)]
    hard = {"text": "Prezident İlham Əliyev 12.03.2026 tarixində BDU və Bakıda iclas keçirdi", "domain": "a", "source": "s"}
    out = select(plain + [hard], 10)
    assert any(x["text"] == hard["text"] and x["subset"] == "challenge" for x in out)


def test_labelstudio_to_conll(tmp_path):
    text = "Bakıda ( Göyçay ) 3 dekabr 2026 keçdi ."
    res = lambda s, e, lab: {"type": "labels", "value": {"start": s, "end": e, "text": text[s:e], "labels": [lab]}}
    export = [{"data": {"text": text},
               "annotations": [{"result": [res(0, 6, "LOC"), res(9, 15, "LOC"), res(18, 31, "DATE")]}]}]
    p = tmp_path / "e.json"
    p.write_text(json.dumps(export))
    out = tmp_path / "o.conll"
    labelstudio_to_conll(p, out)
    toks, labs = read_conll(out)[0]
    assert toks == text.split()
    assert labs == ["B-LOC", "O", "B-LOC", "O", "B-DATE", "I-DATE", "I-DATE", "O", "O"]


def test_labelstudio_misaligned_span_raises(tmp_path):
    export = [{"data": {"text": "Bakıda keçdi"},
               "annotations": [{"result": [{"type": "labels", "value": {"start": 0, "end": 3, "labels": ["LOC"]}}]}]}]
    p = tmp_path / "e.json"
    p.write_text(json.dumps(export))
    with pytest.raises(ValueError):
        labelstudio_to_conll(p, tmp_path / "o.conll")
