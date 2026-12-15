import copy

import pytest

from src.augment import (
    augment_train_set,
    dewiki_quotes,
    has_entity_type,
    is_hard_empty,
)


def _is_valid_iob2(labels: list[str]) -> bool:
    prev_type: str | None = None
    for lab in labels:
        if lab == "O":
            prev_type = None
        elif lab.startswith("B-"):
            prev_type = lab[2:]
        elif lab.startswith("I-"):
            if prev_type != lab[2:]:
                return False
        else:
            return False
    return True


def test_has_entity_type():
    sent = (["Bakı", "və", "SOCAR"], ["B-LOC", "O", "B-ORG"])
    assert has_entity_type(sent, "LOC") is True
    assert has_entity_type(sent, "ORG") is True
    assert has_entity_type(sent, "PER") is False
    assert has_entity_type(([], []), "ORG") is False


def test_is_hard_empty():
    assert is_hard_empty((["Bu", "Bakı", "şəhəridir"], ["O", "O", "O"])) is True
    assert is_hard_empty((["Bakı", "gözəldir"], ["O", "O"])) is False
    assert is_hard_empty((["Bu", "Bakı", "şəhəridir"], ["O", "B-LOC", "O"])) is False
    assert is_hard_empty(([], [])) is False


def test_dewiki_quotes_none_when_no_wiki_quotes():
    assert dewiki_quotes((["«", "Bakı", "»"], ["O", "B-LOC", "O"])) is None
    assert dewiki_quotes((["O'Connor"], ["B-PER"])) is None


def test_dewiki_quotes_patterns_and_iob2_repair():
    # `` ... ''
    res1 = dewiki_quotes((["``", "Azərsu", "''"], ["O", "B-ORG", "O"]))
    assert res1 == (['"', "Azərsu", '"'], ["O", "B-ORG", "O"])

    res1_gui = dewiki_quotes((["``", "Azərsu", "''"], ["O", "B-ORG", "O"]), quote_pair=("«", "»"))
    assert res1_gui == (["«", "Azərsu", "»"], ["O", "B-ORG", "O"])

    # ' '' ... '' '
    res2 = dewiki_quotes(
        (["'", "''", "Azər", "Neft", "''", "'"], ["O", "O", "B-ORG", "I-ORG", "O", "O"]),
        quote_pair=("«", "»"),
    )
    assert res2 == (["«", "Azər", "Neft", "»"], ["O", "B-ORG", "I-ORG", "O"])

    # Gold span accidentally includes opening/closing quote tokens -> stripped to O, entity starts with B-
    res_wrapped = dewiki_quotes(
        (["'", "''", "Azər", "Neft", "''", "'"], ["B-ORG", "I-ORG", "I-ORG", "I-ORG", "I-ORG", "I-ORG"]),
        quote_pair=("«", "»"),
    )
    assert res_wrapped == (["«", "Azər", "Neft", "»"], ["O", "B-ORG", "I-ORG", "O"])
    assert _is_valid_iob2(res_wrapped[1])

    res_single_wrapped = dewiki_quotes((["``", "Bakı", "''"], ["B-LOC", "I-LOC", "I-LOC"]))
    assert res_single_wrapped == (['"', "Bakı", '"'], ["O", "B-LOC", "O"])
    assert _is_valid_iob2(res_single_wrapped[1])

    # Quote token in middle of entity span
    res_mid = dewiki_quotes((["Azər", "``", "Neft", "''"], ["B-ORG", "I-ORG", "I-ORG", "I-ORG"]))
    assert res_mid == (["Azər", '"', "Neft", '"'], ["B-ORG", "O", "B-ORG", "O"])
    assert _is_valid_iob2(res_mid[1])


def test_augment_train_set_determinism_immutability_and_iob2():
    train = [
        (["``", "SOCAR", "''", "şirkəti"], ["B-ORG", "I-ORG", "I-ORG", "O"]),
        (["Bu", "İSTANBUL", "ISIQ"], ["O", "O", "O"]),
        (["Əli", "Bakıya", "getdi"], ["B-PER", "B-LOC", "O"]),
        (["'", "''", "Azər", "Neft", "''", "'"], ["O", "O", "B-ORG", "I-ORG", "O", "O"]),
        (["sadə", "cümlə"], ["O", "O"]),
    ]
    train_orig = copy.deepcopy(train)

    out1 = augment_train_set(
        train,
        seed=123,
        org_oversample=2,
        hard_empty_oversample=3,
        lower_prob=0.4,
        upper_prob=0.4,
        quote_prob=0.6,
    )
    out2 = augment_train_set(
        train,
        seed=123,
        org_oversample=2,
        hard_empty_oversample=3,
        lower_prob=0.4,
        upper_prob=0.4,
        quote_prob=0.6,
    )

    assert train == train_orig
    assert out1 == out2
    for toks, labs in out1:
        assert len(toks) == len(labs)
        assert _is_valid_iob2(labs)


def test_augment_train_set_oversample_casing_and_quote_alternation():
    train = [
        (["``", "SOCAR", "''"], ["O", "B-ORG", "O"]),
        (["'", "''", "Azərsu", "''", "'"], ["O", "O", "B-ORG", "O", "O"]),
        (["Bu", "Bakı"], ["O", "O"]),
        (["İSTANBUL", "ISIQ", "istanbul", "ısıq"], ["B-LOC", "O", "O", "O"]),
    ]

    # Exact oversample counts
    out_os = augment_train_set(train, seed=42, org_oversample=3, hard_empty_oversample=2)
    # 4 base + 2*2 extra ORG + 1*1 extra hard_empty = 9
    assert len(out_os) == 9

    # az_lower behavior
    out_low = augment_train_set(train, seed=42, lower_prob=1.0)
    assert len(out_low) == 8
    assert any(toks == ["istanbul", "ısıq", "istanbul", "ısıq"] for toks, _ in out_low)

    # az_upper behavior
    out_up = augment_train_set(train, seed=42, upper_prob=1.0)
    assert len(out_up) == 8
    assert any(toks == ["İSTANBUL", "ISIQ", "İSTANBUL", "ISIQ"] for toks, _ in out_up)

    # Alternating quotes ('"', '"') and ('«', '»')
    out_q = augment_train_set(train, seed=42, quote_prob=1.0)
    # 2 quoted sentences out of 4
    assert len(out_q) == 6
    converted_quotes = [
        (toks[0], toks[-1])
        for toks, _ in out_q
        if toks[0] in ('"', "«") and toks[-1] in ('"', "»")
    ]
    assert len(converted_quotes) == 2
    assert ('"', '"') in converted_quotes
    assert ("«", "»") in converted_quotes


def test_augment_train_set_validation():
    train = [(["Bakı"], ["B-LOC"])]
    with pytest.raises(ValueError):
        augment_train_set(train, org_oversample=0)
    with pytest.raises(ValueError):
        augment_train_set(train, hard_empty_oversample=0)
    with pytest.raises(ValueError):
        augment_train_set(train, lower_prob=-0.1)
    with pytest.raises(ValueError):
        augment_train_set(train, upper_prob=1.1)
    with pytest.raises(ValueError):
        augment_train_set(train, quote_prob=1.5)
