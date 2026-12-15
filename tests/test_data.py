import pytest

from src.config import LABELS
from src.data import load_wikiann, read_conll, write_conll


def test_conll_roundtrip(tmp_path):
    s = [(["Bakıda", "yaşayır"], ["B-LOC", "O"]), (["Salam"], ["O"])]
    p = tmp_path / "x.conll"
    write_conll(p, s)
    assert read_conll(p) == s and not p.read_text().endswith("\n\n\n")


def test_read_conll_tolerates_spaces_and_trailing_blank(tmp_path):
    p = tmp_path / "y.conll"
    p.write_text("Bakı B-LOC\n\n\n")
    assert read_conll(p) == [(["Bakı"], ["B-LOC"])]


@pytest.mark.slow
def test_load_wikiann_labels_are_strings_and_lists():
    v = load_wikiann("validation")
    assert len(v) == 1000 and isinstance(v[0][0], list)
    assert {l for _, ls in v for l in ls} <= set(LABELS)
