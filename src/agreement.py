from sklearn.metrics import cohen_kappa_score

from src.audit import extract_spans
from src.data import Sentence


def _check(a: list[Sentence], b: list[Sentence]) -> None:
    if len(a) != len(b) or any(len(x[0]) != len(y[0]) for x, y in zip(a, b)):
        raise ValueError("annotations differ in sentence or token count")


def span_f1(a: list[Sentence], b: list[Sentence]) -> dict:
    """Exact span+type match; `a` is treated as gold."""
    _check(a, b)
    tp = ng = npred = 0
    for (_, la), (_, lb) in zip(a, b):
        sa, sb = set(extract_spans(la)), set(extract_spans(lb))
        tp, ng, npred = tp + len(sa & sb), ng + len(sa), npred + len(sb)
    p, r = (tp / npred if npred else 0.0), (tp / ng if ng else 0.0)
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0}


def token_kappa(a: list[Sentence], b: list[Sentence], non_o_only: bool = False) -> float | None:
    """Cohen's kappa over BIO labels. non_o_only keeps tokens where at least one annotator said non-O."""
    _check(a, b)
    pairs = [(x, y) for (_, la), (_, lb) in zip(a, b) for x, y in zip(la, lb)]
    if non_o_only:
        pairs = [(x, y) for x, y in pairs if x != "O" or y != "O"]
    if len({l for p in pairs for l in p}) < 2:
        return None
    x, y = zip(*pairs)
    return float(cohen_kappa_score(x, y))
