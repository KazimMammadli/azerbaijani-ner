import re
from collections import Counter, defaultdict

from src.audit import extract_spans
from src.data import Sentence
from src.text import az_lower

_MONTHS = {"yanvar", "fevral", "mart", "aprel", "may", "iyun", "iyul", "avqust",
           "sentyabr", "oktyabr", "noyabr", "dekabr"}
_NUMERIC_DATE = re.compile(r"\d{1,2}[./]\d{1,2}[./]\d{4}")
_ORD_YEAR = re.compile(r"\d{4}-c[ıiuü]")


class DictTagger:
    def fit(self, sents: list[Sentence]) -> None:
        votes = defaultdict(Counter)
        for toks, labs in sents:
            for t, s, e in extract_spans(labs):
                votes[tuple(az_lower(x) for x in toks[s:e])][t] += 1
        self.lexicon = {k: c.most_common(1)[0][0] for k, c in votes.items()}
        self.max_len = max((len(k) for k in self.lexicon), default=0)

    def predict(self, tokens: list[str]) -> list[str]:
        out, i, low = ["O"] * len(tokens), 0, [az_lower(t) for t in tokens]
        while i < len(tokens):
            for n in range(min(self.max_len, len(tokens) - i), 0, -1):
                typ = self.lexicon.get(tuple(low[i:i + n]))
                if typ:
                    out[i:i + n] = [f"B-{typ}"] + [f"I-{typ}"] * (n - 1)
                    i += n
                    break
            else:
                i += 1
        return out


def _date_len(low: list[str], i: int) -> int:
    t = low[i]
    nxt = low[i + 1] if i + 1 < len(low) else ""
    if _NUMERIC_DATE.fullmatch(t):
        return 1
    if _ORD_YEAR.fullmatch(t) and nxt.startswith("il"):
        return 2
    if t.isdigit() and len(t) <= 2 and nxt in _MONTHS and i + 2 < len(low) and re.fullmatch(r"\d{4}", low[i + 2]):
        return 3
    if t in _MONTHS and nxt.startswith("ay"):
        return 2
    return 0


def date_tag(tokens: list[str]) -> list[str]:
    out, i, low = ["O"] * len(tokens), 0, [az_lower(t) for t in tokens]
    while i < len(tokens):
        n = _date_len(low, i)
        if n:
            out[i:i + n] = ["B-DATE"] + ["I-DATE"] * (n - 1)
            i += n
        else:
            i += 1
    return out
