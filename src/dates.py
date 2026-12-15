"""Deterministic Azerbaijani DATE span recognizer (GUIDELINES.md §2 & §3.1)."""

import re

_MONTHS = (
    "yanvar|fevral|mart|aprel|may|iyun|iyul|avqust|sentyabr|oktyabr|noyabr|dekabr"
)
_MONTH_SUFFIX = r"(?:[ıiuü](?:n(?:d[aə](?:k[ıi])?)?)?|[aə]|d[aə](?:k[ıi])?|d[aə]n|l[aə]|d[ıiuü]r)?"
_DAY_NUM = r"(?:0?[1-9]|[12]\d|3[01])"
_DAY_POSS_SUFFIX = r"-(?:s?[ıiuü](?:n(?:[aə]|d[aə]n?)?)?|d[aə](?:k|n|k[ıi])?|n?[aə])"
_YEAR_4 = r"(?:1\d{3}|20\d{2}|21\d{2})"
_ORD = r"-c[ıiuü]"
_IL_WORD = r"il(?:lər)?(?:in(?:dən|də(?:ki)?)?|i|ə|dən|də(?:ki)?|lə|dir)?"
_AY_WORD = r"ay(?:ı(?:n(?:ın|a|da(?:kı)?|dan|dır)?)?|a|da|dan|lar(?:ı(?:n(?:da|dan)?)?)?)"
_ASR_WORD = r"əsr(?:lər)?(?:in(?:dən|də(?:ki)?)?|i|ə|dən|də(?:ki)?|lə|dir)?"
_ROMAN = r"(?:x{1,2}(?:[iı]x|[iı]v|v?[iı]{0,3})?|v[iı]{0,3}|[iı](?:x|v|[iı]{0,2}))"
_YEAR_PREFIX_OPT = rf"(?:{_YEAR_4}{_ORD}\s+il(?:in)?\s+)?"
_NUM_DATE_SUFFIX = rf"(?:{_ORD}\s+{_IL_WORD}|-(?:s?[ıiuü](?:n(?:[aə]|d[aə]n?)?)?|d[aə](?:k|n|k[ıi])?|n?[aə]))?"

_PATTERNS = [
    # 1. Day + Month (+ optional Year (+ optional ordinal + il...))
    re.compile(
        rf"(?<!\w){_DAY_NUM}\s+(?:{_MONTHS}){_MONTH_SUFFIX}"
        rf"(?:\s+{_YEAR_4}(?:{_ORD}\s+{_IL_WORD})?)?(?!\w)"
    ),
    # 2a. (Optional Year-ord il(in)) + Month-gen + Day-poss
    re.compile(
        rf"(?<!\w){_YEAR_PREFIX_OPT}(?:{_MONTHS})[ıiuü]n\s+{_DAY_NUM}{_DAY_POSS_SUFFIX}(?!\w)"
    ),
    # 2b. (Optional Year-ord il(in)) + Month + ay...
    re.compile(
        rf"(?<!\w){_YEAR_PREFIX_OPT}(?:{_MONTHS})\s+{_AY_WORD}(?!\w)"
    ),
    # 2c. Year-ord il(in) + inflected Month
    re.compile(
        rf"(?<!\w){_YEAR_4}{_ORD}\s+il(?:in)?\s+(?:{_MONTHS})(?:[ıiuü](?:n(?:d[aə](?:k[ıi])?|d[aə]n)?)?|d[aə]n?)(?!\w)"
    ),
    # 3a. Numeric DD.MM.YYYY / DD/MM/YYYY / DD-MM-YYYY
    re.compile(
        rf"(?<!\w)(?<!\d[./-]){_DAY_NUM}([./-])(?:0?[1-9]|1[0-2])\1{_YEAR_4}"
        rf"{_NUM_DATE_SUFFIX}(?!\w)(?![./-]\d)"
    ),
    # 3b. Numeric YYYY-MM-DD / YYYY.MM.DD / YYYY/MM/DD
    re.compile(
        rf"(?<!\w)(?<!\d[./-]){_YEAR_4}([-./])(?:0?[1-9]|1[0-2])\1{_DAY_NUM}"
        rf"{_NUM_DATE_SUFFIX}(?!\w)(?![./-]\d)"
    ),
    # 4. Year / year-range with ordinal suffix + il/illər
    re.compile(
        rf"(?<!\w){_YEAR_4}(?:\s*[-–]\s*{_YEAR_4})?{_ORD}\s+{_IL_WORD}(?!\w)"
    ),
    # 5. Centuries (Roman or Arabic ordinal + əsr...)
    re.compile(
        rf"(?<!\w)(?:{_ROMAN}(?:\s*[-–]\s*{_ROMAN})?|"
        rf"(?:[1-9]|[12]\d)(?:\s*[-–]\s*(?:[1-9]|[12]\d))?{_ORD})\s+{_ASR_WORD}(?!\w)"
    ),
]


def _az_lower_1to1(text: str) -> str:
    """Lowercase Azerbaijani text while preserving exact 1-to-1 character indices."""
    out = []
    for c in text:
        if c == "İ":
            out.append("i")
        elif c == "I":
            out.append("ı")
        else:
            lc = c.lower()
            out.append(lc if len(lc) == 1 else c)
    return "".join(out)


def extract_date_spans(text: str) -> list[dict]:
    """Return non-overlapping longest-match Azerbaijani DATE spans sorted by start."""
    if not text:
        return []
    lowered = _az_lower_1to1(text)
    candidates: list[tuple[int, int]] = []
    for pat in _PATTERNS:
        for m in pat.finditer(lowered):
            candidates.append((m.start(), m.end()))

    # Longest match first, tie-break by earliest start.
    candidates.sort(key=lambda span: (-(span[1] - span[0]), span[0]))
    selected: list[tuple[int, int]] = []
    for s, e in candidates:
        if all(e <= ps or s >= pe for ps, pe in selected):
            selected.append((s, e))

    selected.sort(key=lambda span: span[0])
    return [
        {"text": text[s:e], "label": "DATE", "start": s, "end": e}
        for s, e in selected
    ]
