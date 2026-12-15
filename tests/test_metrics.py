from src.config import SEED  # noqa: F401
from src.metrics import (bootstrap_ci, confusion_matrix, error_breakdown, paired_bootstrap,
                         recall_by_seen, seqeval_report)


def test_error_breakdown_categories_and_invariant():
    gold = [["B-ORG", "I-ORG", "O", "B-LOC", "O", "B-PER"]]
    pred = [["B-ORG", "O", "O", "B-ORG", "O", "O"]]
    r = error_breakdown(gold, pred)
    assert (r["boundary"], r["wrong_type"], r["missed"], r["spurious"], r["correct"]) == (1, 1, 1, 0, 0)
    assert r["correct"] + r["wrong_type"] + r["boundary"] + r["boundary_and_type"] + r["missed"] == 3


def test_spurious_when_no_gold_overlap():
    assert error_breakdown([["O", "O"]], [["B-PER", "O"]])["spurious"] == 1


def test_types_filter_excludes_date():
    g = [["B-DATE", "O", "B-PER"]]
    p = [["O", "O", "B-PER"]]
    assert seqeval_report(g, p, types={"PER", "ORG", "LOC"})["micro avg"]["f1-score"] == 1.0


def test_confusion_counts_same_boundary_only():
    g = [["B-LOC", "B-ORG"]]
    p = [["B-ORG", "B-ORG"]]
    assert confusion_matrix(g, p) == {("LOC", "ORG"): 1, ("ORG", "ORG"): 1}


def test_bootstrap_ci_perfect_is_one_and_seeded():
    g = [["B-PER", "O"]] * 20
    assert bootstrap_ci(g, g) == (1.0, 1.0, 1.0)
    g2 = [["B-PER", "O"], ["O", "B-LOC"]] * 10
    p2 = [["B-PER", "O"], ["O", "O"]] * 10
    assert bootstrap_ci(g2, p2) == bootstrap_ci(g2, p2)


def test_paired_bootstrap_detects_clear_winner():
    g = [["B-PER", "O"]] * 30
    r = paired_bootstrap(g, g, [["O", "O"]] * 30)
    assert r["delta"] == 1.0 and r["ci_low"] > 0 and r["p_a_better"] == 1.0


def test_recall_by_seen():
    g = [["B-LOC", "O", "B-LOC"]]
    toks = [["Bakı", "a", "Gəncə"]]
    p = [["B-LOC", "O", "O"]]
    assert recall_by_seen(g, p, {("LOC", "bakı")}, tokens=toks) == {"seen": 1.0, "unseen": 0.0}


def test_cluster_bootstrap_matches_sentence_for_singletons_and_widens_for_clusters():
    g = [["B-PER", "O"]] * 20 + [["B-LOC", "O"]] * 20
    p = [["B-PER", "O"]] * 20 + [["O", "O"]] * 20
    # Singleton groups must match sentence-level bootstrap identically
    singletons = list(range(len(g)))
    assert bootstrap_ci(g, p, n=500, seed=7, groups=singletons) == bootstrap_ci(g, p, n=500, seed=7)
    # Coarse correlated clusters (2 big clusters of 20 each) must have wider CI than 40 singletons
    coarse = [0] * 20 + [1] * 20
    f1_s, lo_s, hi_s = bootstrap_ci(g, p, n=500, seed=7)
    f1_c, lo_c, hi_c = bootstrap_ci(g, p, n=500, seed=7, groups=coarse)
    assert f1_c == f1_s and (hi_c - lo_c) > (hi_s - lo_s)
    # Paired cluster bootstrap works with groups
    pb = paired_bootstrap(g, g, p, n=500, seed=7, groups=[i // 2 for i in range(len(g))])
    assert pb["delta"] > 0 and pb["ci_low"] > 0 and pb["p_a_better"] == 1.0
