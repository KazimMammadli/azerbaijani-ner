import re
import unicodedata

_ZERO_WIDTH = dict.fromkeys(map(ord, "​‌‍­﻿"))
_CYR_SCHWA = {ord("ә"): "ə", ord("Ә"): "Ə"}
_CYR_HOMOGLYPHS = {
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x", "к": "k", "і": "i", "ј": "j",
    "А": "A", "В": "B", "Е": "E", "К": "K", "М": "M", "Н": "H", "О": "O", "Р": "P", "С": "C", "Т": "T", "Х": "X", "І": "I",
}
_TOKEN = re.compile(r"\d+(?:[.,]\d+)+|\w+(?:-\w+)*|[^\w\s]")


def az_lower(s: str) -> str:
    return s.replace("İ", "i").replace("I", "ı").lower()


def az_upper(s: str) -> str:
    """Azerbaijani-aware uppercase preserving dotted İ and dotless I."""
    return s.replace("i", "İ").replace("ı", "I").upper()


def normalize(s: str) -> str:
    return unicodedata.normalize("NFC", s).translate(_ZERO_WIDTH).translate(_CYR_SCHWA)


def normalize_mixed_token(token: str) -> str:
    """Normalize token and repair Cyrillic homoglyphs only when mixed with Latin letters."""
    t = normalize(token)
    has_latin = any("LATIN" in unicodedata.name(c, "") for c in t if c.isalpha())
    if has_latin and any(c in _CYR_HOMOGLYPHS for c in t):
        return "".join(_CYR_HOMOGLYPHS.get(c, c) for c in t)
    return t


def normalize_tokens(tokens: list[str]) -> list[str]:
    """Normalize a list of tokens, preserving exact length."""
    return [normalize_mixed_token(t) for t in tokens]


def _clean_with_offsets(text: str) -> tuple[str, list[int], list[int]]:
    """Build normalized text alongside per-character raw (start, end) offsets."""
    cleaned_chars: list[str] = []
    starts: list[int] = []
    ends: list[int] = []
    i = 0
    n = len(text)
    while i < n:
        if ord(text[i]) in _ZERO_WIDTH:
            i += 1
            continue
        j = i + 1
        while j < n and ord(text[j]) not in _ZERO_WIDTH and unicodedata.combining(text[j]) != 0:
            j += 1
        raw_cluster = text[i:j]
        nfc_cluster = unicodedata.normalize("NFC", raw_cluster).translate(_CYR_SCHWA)
        if len(nfc_cluster) == len(raw_cluster):
            for k, ch in enumerate(nfc_cluster):
                cleaned_chars.append(ch)
                starts.append(i + k)
                ends.append(i + k + 1)
        else:
            for ch in nfc_cluster:
                cleaned_chars.append(ch)
                starts.append(i)
                ends.append(j)
        i = j
    return "".join(cleaned_chars), starts, ends


def tokenize(sentence: str) -> list[str]:
    return _TOKEN.findall(normalize(sentence))


def tokenize_with_offsets(text: str) -> list[tuple[str, int, int]]:
    """Tokenize and normalize text while returning (token, raw_start, raw_end) offsets."""
    cleaned, orig_starts, orig_ends = _clean_with_offsets(text)
    return [
        (normalize_mixed_token(m.group()), orig_starts[m.start()], orig_ends[m.end() - 1])
        for m in _TOKEN.finditer(cleaned)
    ]
