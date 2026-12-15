from src.text import (
    az_lower,
    az_upper,
    normalize,
    normalize_mixed_token,
    normalize_tokens,
    tokenize,
    tokenize_with_offsets,
)


def test_az_lower_dotted_dotless():
    assert az_lower("İSTANBUL") == "istanbul" and az_lower("ISIQ") == "ısıq"


def test_az_upper_dotted_dotless():
    assert az_upper("istanbul") == "İSTANBUL"
    assert az_upper("ısıq") == "ISIQ"
    assert az_upper("Bakı") == "BAKI"
    assert az_upper("Əli") == "ƏLİ"
    assert az_upper("İıiI") == "İIİI"


def test_normalize_strips_zero_width_and_cyrillic_schwa():
    assert normalize("Ba\u200bkı") == "Bakı"
    assert normalize("Әli") == "Əli"


def test_tokenize_splits_all_punct_keeps_numbers():
    assert tokenize("«Azərsu»,") == ["«", "Azərsu", "»", ","]
    assert tokenize("3.5 mln, 12.03.2026 tarixində (Bakı).") == [
        "3.5", "mln", ",", "12.03.2026", "tarixində", "(", "Bakı", ")", ".",
    ]
    assert tokenize("Bakı-Tbilisi") == ["Bakı-Tbilisi"]


def test_normalize_mixed_token_repairs_mixed_preserves_pure_cyrillic():
    # Mixed Cyrillic-homoglyph + Latin tokens are repaired
    assert normalize_mixed_token("Оsmаnlı") == "Osmanlı"
    assert normalize_mixed_token("Nəhаyət") == "Nəhayət"
    assert normalize_mixed_token("Аzərbаycаndа") == "Azərbaycanda"
    assert normalize_mixed_token("Вakı") == "Bakı"
    assert normalize_mixed_token("Мəktəb") == "Məktəb"
    assert normalize_mixed_token("Нəyat") == "Həyat"
    assert normalize_mixed_token("Рresident") == "President"
    assert normalize_mixed_token("Тbilisi") == "Tbilisi"
    assert normalize_mixed_token("Хəzər") == "Xəzər"
    assert normalize_mixed_token("Іlham") == "Ilham"
    assert normalize_mixed_token("іnkişaf") == "inkişaf"
    assert normalize_mixed_token("јurnal") == "jurnal"
    assert normalize_mixed_token("SOCAР") == "SOCAP"
    assert normalize_mixed_token("Еnerji") == "Enerji"
    assert normalize_mixed_token("Кür") == "Kür"
    assert normalize_mixed_token("уoldа") == "yolda"

    # Pure Cyrillic tokens stay untouched
    assert normalize_mixed_token("Юткевич") == "Юткевич"
    assert normalize_mixed_token("Москва") == "Москва"
    assert normalize_mixed_token("С.") == "С."
    assert normalize_mixed_token("АЕО") == "АЕО"
    assert normalize_mixed_token("аео") == "аео"

    # Pure Latin and normalization cases
    assert normalize_mixed_token("SOCAR-ın") == "SOCAR-ın"
    assert normalize_mixed_token("Ba\u200bkı") == "Bakı"
    assert normalize_mixed_token("әАzər") == "əAzər"


def test_normalize_tokens_preserves_length():
    tokens = ["Юткевич", "Оsmаnlı", "С.", "Nəhаyət", "Bakı"]
    out = normalize_tokens(tokens)
    assert len(out) == len(tokens)
    assert out == ["Юткевич", "Osmanlı", "С.", "Nəhayət", "Bakı"]
    assert normalize_tokens([]) == []


def test_tokenize_with_offsets_equivalence_and_bounds():
    samples = [
        "«Azərsu»,",
        "3.5 mln, 12.03.2026 tarixində (Bakı).",
        "SOCAR-ın Bakı-Tbilisi layihəsi",
        "\u200bBa\u200bkı\u200c və\u00ad \ufeffGəncə\u200b",
        "Әli və Әhməd",
        "Bo\u0308lgə və I\u0307stanbul və c\u0327ay",
        "Оsmаnlı Юткевич Москва С. Nəhаyət Аzərbаycаndа",
        "   ",
        "\u200b\u200c\ufeff",
        "",
    ]
    for text in samples:
        res = tokenize_with_offsets(text)
        assert [tok for tok, _, _ in res] == normalize_tokens(tokenize(text))
        prev_end = 0
        for tok, start, end in res:
            assert isinstance(tok, str) and tok
            assert 0 <= start < end <= len(text)
            assert start >= prev_end
            prev_end = end


def test_tokenize_with_offsets_exact_raw_slices():
    text_zw = "\u200bBa\u200bkı\u200c və\u00ad \ufeffGəncə\u200b"
    res_zw = tokenize_with_offsets(text_zw)
    assert [(tok, text_zw[s:e]) for tok, s, e in res_zw] == [
        ("Bakı", "Ba\u200bkı"),
        ("və", "və"),
        ("Gəncə", "Gəncə"),
    ]

    text_nfd = "Bo\u0308lgə I\u0307stanbul"
    res_nfd = tokenize_with_offsets(text_nfd)
    assert [(tok, text_nfd[s:e]) for tok, s, e in res_nfd] == [
        ("Bölgə", "Bo\u0308lgə"),
        ("İstanbul", "I\u0307stanbul"),
    ]

    text_punct = "«Azərsu»,"
    assert tokenize_with_offsets(text_punct) == [
        ("«", 0, 1),
        ("Azərsu", 1, 7),
        ("»", 7, 8),
        (",", 8, 9),
    ]
