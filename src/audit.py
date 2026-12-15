from collections import Counter, defaultdict

from src.data import Sentence
from src.text import az_lower


def extract_spans(labels: list[str]) -> list[tuple[str, int, int]]:
    spans, start, typ = [], None, None
    for i, l in enumerate(labels + ["O"]):
        tag, _, t = l.partition("-")
        if typ is not None and (tag != "I" or t != typ):
            spans.append((typ, start, i))
            typ = None
        if tag == "B" or (tag == "I" and typ is None):
            start, typ = i, t
    return spans


def label_stats(sents: list[Sentence]) -> dict:
    counts, ent_lens = Counter(), []
    for _, labs in sents:
        for t, s, e in extract_spans(labs):
            counts[t] += 1
            ent_lens.append(e - s)
    n = len(sents)
    return {
        "n_sents": n,
        "n_tokens": sum(len(t) for t, _ in sents),
        "label_counts": dict(counts),
        "sent_len_mean": sum(len(t) for t, _ in sents) / n if n else 0.0,
        "ent_len_mean": sum(ent_lens) / len(ent_lens) if ent_lens else 0.0,
        "n_empty": sum(1 for t, _ in sents if not t),
        "n_no_entity": sum(1 for _, l in sents if not extract_spans(l)),
    }


def _key(tokens):
    return tuple(az_lower(t.strip()) for t in tokens)


def _template(tokens, labels):
    out, i = [], 0
    spans = {s: (t, e) for t, s, e in extract_spans(labels)}
    while i < len(tokens):
        if i in spans:
            t, e = spans[i]
            out.append(f"<{t}>")
            i = e
        else:
            out.append(az_lower(tokens[i].strip()))
            i += 1
    return tuple(out)


def exact_overlap(a: list[Sentence], b: list[Sentence]) -> list[int]:
    seen = {_key(t) for t, _ in b}
    return [i for i, (t, _) in enumerate(a) if _key(t) in seen]


def template_overlap(a: list[Sentence], b: list[Sentence]) -> list[int]:
    seen = {_template(*s) for s in b}
    return [i for i, s in enumerate(a) if _template(*s) in seen]


def near_dup(a: list[Sentence], b: list[Sentence], threshold: float = 0.9) -> list[tuple[int, int, float]]:
    sets_b = [set(_key(t)) for t, _ in b]
    index = defaultdict(list)
    for j, s in enumerate(sets_b):
        for tok in s:
            index[tok].append(j)
    out = []
    for i, (t, _) in enumerate(a):
        sa = set(_key(t))
        shared = Counter(j for tok in sa for j in index.get(tok, ()))
        for j, c in shared.items():
            jac = c / (len(sa) + len(sets_b[j]) - c)
            if jac >= threshold:
                out.append((i, j, jac))
    return out


def _entities(sents):
    for toks, labs in sents:
        for t, s, e in extract_spans(labs):
            yield t, " ".join(az_lower(x) for x in toks[s:e])


def entity_set(sents: list[Sentence]) -> set[tuple[str, str]]:
    return set(_entities(sents))


def entity_overlap(train: list[Sentence], test: list[Sentence]) -> dict:
    seen = entity_set(train)
    n = exact = prefix = 0
    for t, text in _entities(test):
        n += 1
        exact += (t, text) in seen
        # shortcut: prefix match needs >=3 chars so one-letter entities don't match everything
        prefix += (t, text) in seen or any((t, text[:k]) in seen for k in range(3, len(text) + 1))
    return {
        "test_entities": n, "seen_exact": exact, "seen_prefix": prefix,
        "ratio_exact": exact / n if n else 0.0, "ratio_prefix": prefix / n if n else 0.0,
    }
