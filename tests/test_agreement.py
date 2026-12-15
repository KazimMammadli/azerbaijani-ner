import pytest

from src.agreement import span_f1, token_kappa
from src.freeze import check_frozen, freeze


def test_identical_gives_one():
    a = [(["x", "y"], ["B-PER", "O"])]
    assert span_f1(a, a)["f1"] == 1.0 and token_kappa(a, a) == 1.0


def test_partial_overlap_is_miss():
    a = [(["a", "b"], ["B-ORG", "I-ORG"])]
    b = [(["a", "b"], ["B-ORG", "O"])]
    assert span_f1(a, b)["f1"] == 0.0


def test_kappa_non_o_only_ignores_shared_O():
    a = [(["a", "b", "c", "d"], ["B-PER", "O", "O", "O"])]
    b = [(["a", "b", "c", "d"], ["B-ORG", "O", "O", "O"])]
    assert token_kappa(a, b, non_o_only=True) is not None
    assert token_kappa(a, b, non_o_only=True) < token_kappa(a, b)


def test_kappa_single_class_returns_none():
    a = [(["a"], ["O"])]
    assert token_kappa(a, a, non_o_only=True) is None


def test_length_mismatch_raises():
    with pytest.raises(ValueError):
        span_f1([(["a"], ["O"])], [(["a", "b"], ["O", "O"])])
    with pytest.raises(ValueError):
        token_kappa([(["a"], ["O"])], [], non_o_only=False)


def test_freeze_and_check(tmp_path, monkeypatch):
    f = tmp_path / "t.conll"
    f.write_text("a\tO\n")
    monkeypatch.setattr("src.freeze.FROZEN_FILE", tmp_path / "FROZEN.sha256")
    with pytest.raises(RuntimeError):
        check_frozen(f)
    freeze(f)
    check_frozen(f)
    f.write_text("b\tO\n")
    with pytest.raises(RuntimeError):
        check_frozen(f)
