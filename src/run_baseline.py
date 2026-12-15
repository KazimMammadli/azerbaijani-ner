import argparse

import mlflow

from src.baseline import DictTagger, date_tag
from src.config import ENTITY_TYPES, EXPERIMENT, OWN_TEST, TRACKING_URI
from src.data import load_wikiann, read_conll
from src.evaluate import evaluate_on, log_eval
from src.freeze import check_frozen
from src.metrics import bootstrap_ci, restrict, seqeval_report


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--tracking-uri", default=TRACKING_URI)
    ap.add_argument("--skip-own-test", action="store_true")
    a = ap.parse_args(argv)
    if not a.skip_own_test:
        check_frozen(OWN_TEST)
    train, test = load_wikiann("train"), load_wikiann("test")
    own = None if a.skip_own_test else read_conll(OWN_TEST)
    tagger = DictTagger()
    tagger.fit(train)

    mlflow.set_tracking_uri(a.tracking_uri)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name="baseline-dict"):
        mlflow.log_param("model", "dict")
        for name, gold in [("wikiann_test", test)] + ([("own_test", own)] if own else []):
            log_eval(name, evaluate_on(gold, [tagger.predict(t) for t, _ in gold], train, ENTITY_TYPES))
    if own:
        with mlflow.start_run(run_name="baseline-date-regex"):
            mlflow.log_param("model", "date-regex")
            g = [restrict(l, {"DATE"}) for _, l in own]
            p = [date_tag(t) for t, _ in own]
            f1, lo, hi = bootstrap_ci(g, p)
            rep = seqeval_report(g, p)["micro avg"]
            mlflow.log_metrics({"own_test_date_f1": f1, "own_test_date_f1_ci_low": lo, "own_test_date_f1_ci_high": hi,
                                "own_test_date_p": rep["precision"], "own_test_date_r": rep["recall"]})


if __name__ == "__main__":
    main()
