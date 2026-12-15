import numpy as np
from seqeval.metrics import classification_report
from seqeval.scheme import IOB2

from src.audit import extract_spans
from src.config import SEED
from src.text import az_lower


def restrict(labels: list[str], types: set[str] | None) -> list[str]:
    if types is None:
        return labels
    return [l if l == "O" or l[2:] in types else "O" for l in labels]


def seqeval_report(gold, pred, types=None) -> dict:
    g = [restrict(s, types) for s in gold]
    p = [restrict(s, types) for s in pred]
    return classification_report(g, p, output_dict=True, mode="strict", scheme=IOB2, zero_division=0)


def error_breakdown(gold, pred) -> dict:
    r = dict.fromkeys(["correct", "wrong_type", "boundary", "boundary_and_type", "missed", "spurious"], 0)
    for g_labs, p_labs in zip(gold, pred):
        gs, ps = extract_spans(g_labs), extract_spans(p_labs)
        for gt, gs0, ge in gs:
            best, best_ov = None, 0
            for pt, ps0, pe in ps:
                ov = min(ge, pe) - max(gs0, ps0)
                if ov > best_ov:
                    best, best_ov = (pt, ps0, pe), ov
            if best is None:
                r["missed"] += 1
            elif (best[1], best[2]) == (gs0, ge):
                r["correct" if best[0] == gt else "wrong_type"] += 1
            else:
                r["boundary" if best[0] == gt else "boundary_and_type"] += 1
        r["spurious"] += sum(
            1 for _, ps0, pe in ps if not any(min(ge, pe) > max(gs0, ps0) for _, gs0, ge in gs))
    return r


def confusion_matrix(gold, pred) -> dict[tuple[str, str], int]:
    out: dict[tuple[str, str], int] = {}
    for g_labs, p_labs in zip(gold, pred):
        by_bounds = {(s, e): t for t, s, e in extract_spans(p_labs)}
        for gt, s, e in extract_spans(g_labs):
            if (s, e) in by_bounds:
                key = (gt, by_bounds[(s, e)])
                out[key] = out.get(key, 0) + 1
    return out


def _counts(gold, pred, types) -> np.ndarray:
    rows = []
    for g_labs, p_labs in zip(gold, pred):
        gs = {x for x in extract_spans(g_labs) if types is None or x[0] in types}
        ps = {x for x in extract_spans(p_labs) if types is None or x[0] in types}
        rows.append((len(gs & ps), len(gs), len(ps)))
    return np.array(rows, dtype=float)


def _f1(c: np.ndarray) -> np.ndarray:
    tp, ng, np_ = c[..., 0].sum(-1), c[..., 1].sum(-1), c[..., 2].sum(-1)
    return np.divide(2 * tp, ng + np_, out=np.zeros_like(tp), where=(ng + np_) > 0)


def _aggregate_groups(c: np.ndarray, groups) -> np.ndarray:
    if groups is None:
        return c
    if len(groups) != len(c):
        raise ValueError(f"groups length {len(groups)} != counts length {len(c)}")
    order: dict = {}
    for g in groups:
        if g not in order:
            order[g] = len(order)
    agg = np.zeros((len(order), c.shape[1]), dtype=float)
    for row, g in zip(c, groups):
        agg[order[g]] += row
    return agg


def bootstrap_ci(gold, pred, n: int = 1000, seed: int = SEED, types=None, groups=None) -> tuple[float, float, float]:
    c = _aggregate_groups(_counts(gold, pred, types), groups)
    idx = np.random.default_rng(seed).integers(0, len(c), (n, len(c)))
    lo, hi = np.percentile(_f1(c[idx]), [2.5, 97.5])
    return float(_f1(c)), float(lo), float(hi)


def paired_bootstrap(gold, pred_a, pred_b, n: int = 1000, seed: int = SEED, types=None, groups=None) -> dict:
    ca = _aggregate_groups(_counts(gold, pred_a, types), groups)
    cb = _aggregate_groups(_counts(gold, pred_b, types), groups)
    idx = np.random.default_rng(seed).integers(0, len(ca), (n, len(ca)))
    d = _f1(ca[idx]) - _f1(cb[idx])
    lo, hi = np.percentile(d, [2.5, 97.5])
    return {"delta": float(_f1(ca) - _f1(cb)), "ci_low": float(lo), "ci_high": float(hi),
            "p_a_better": float((d > 0).mean())}


def recall_by_seen(gold, pred, train_entities, tokens) -> dict:
    hit = {"seen": [0, 0], "unseen": [0, 0]}
    for g_labs, p_labs, toks in zip(gold, pred, tokens):
        ps = set(extract_spans(p_labs))
        for t, s, e in extract_spans(g_labs):
            k = "seen" if (t, " ".join(az_lower(x) for x in toks[s:e])) in train_entities else "unseen"
            hit[k][1] += 1
            hit[k][0] += (t, s, e) in ps
    return {k: (h / n if n else None) for k, (h, n) in hit.items()}
