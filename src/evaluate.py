import mlflow

from src.audit import entity_set, exact_overlap, template_overlap
from src.data import Sentence
from src.metrics import bootstrap_ci, error_breakdown, recall_by_seen, restrict, seqeval_report


def evaluate_on(gold: list[Sentence], pred: list[list[str]], train_sents: list[Sentence], types: set[str]) -> dict:
    """Metrics on `types` only; other gold types (e.g. DATE) count as O."""
    toks = [t for t, _ in gold]
    g = [restrict(l, types) for _, l in gold]
    p = [restrict(l, types) for l in pred]
    f1, lo, hi = bootstrap_ci(g, p)
    per_label = {k: v for k, v in seqeval_report(g, p).items() if k in types}

    dup = set(exact_overlap(gold, train_sents)) | set(template_overlap(gold, train_sents))
    keep = [i for i in range(len(gold)) if i not in dup]
    dedup_f1 = bootstrap_ci([g[i] for i in keep], [p[i] for i in keep], n=200)[0] if keep else None

    rec = recall_by_seen(g, p, entity_set(train_sents), toks)
    return {
        "full": {"micro_f1": f1, "ci_low": lo, "ci_high": hi, "per_label": per_label},
        "dedup": {"micro_f1": dedup_f1, "n_kept": len(keep)},
        "seen_recall": rec["seen"], "unseen_recall": rec["unseen"],
        "errors": error_breakdown(g, p),
    }


def log_eval(prefix: str, res: dict) -> None:
    m = {f"{prefix}_f1": res["full"]["micro_f1"], f"{prefix}_f1_ci_low": res["full"]["ci_low"],
         f"{prefix}_f1_ci_high": res["full"]["ci_high"], f"{prefix}_f1_dedup": res["dedup"]["micro_f1"],
         f"{prefix}_recall_seen": res["seen_recall"], f"{prefix}_recall_unseen": res["unseen_recall"]}
    for lab, v in res["full"]["per_label"].items():
        m.update({f"{prefix}_{lab}_p": v["precision"], f"{prefix}_{lab}_r": v["recall"], f"{prefix}_{lab}_f1": v["f1-score"]})
    mlflow.log_metrics({k: v for k, v in m.items() if v is not None})
