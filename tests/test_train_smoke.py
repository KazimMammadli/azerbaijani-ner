import subprocess
import sys

import pytest

from src.evaluate import evaluate_on

TYPES = {"PER", "ORG", "LOC"}


def test_evaluate_on_dedup_excludes_train_duplicates():
    train = [(["Bakı", "rayonu"], ["B-LOC", "O"])]
    gold = [(["Bakı", "rayonu"], ["B-LOC", "O"]), (["Gəncə", "şəhəri"], ["B-LOC", "O"])]
    pred = [["O", "O"], ["B-LOC", "O"]]
    r = evaluate_on(gold, pred, train, TYPES)
    assert r["full"]["micro_f1"] == pytest.approx(2 / 3)
    assert r["dedup"]["micro_f1"] == 1.0 and r["dedup"]["n_kept"] == 1
    assert r["unseen_recall"] == 1.0 and r["seen_recall"] == 0.0


def test_evaluate_on_ignores_date_in_gold():
    gold = [(["3", "dekabr", "Bakı"], ["B-DATE", "I-DATE", "B-LOC"])]
    r = evaluate_on(gold, [["O", "O", "B-LOC"]], [], TYPES)
    assert r["full"]["micro_f1"] == 1.0


@pytest.mark.slow
def test_train_refuses_unfrozen_own_test(tmp_path):
    r = subprocess.run([sys.executable, "-m", "src.train", "--model", "xlmr", "--max-train", "16", "--epochs", "1",
                        "--tracking-uri", f"sqlite:///{tmp_path}/m.db"], capture_output=True, text=True)
    assert r.returncode != 0 and "frozen" in r.stderr.lower()


@pytest.mark.slow
def test_smoke_run_logs_single_run_with_metrics(tmp_path):
    import mlflow
    uri = f"sqlite:///{tmp_path}/m.db"
    r = subprocess.run([sys.executable, "-m", "src.train", "--model", "xlmr", "--max-train", "64", "--epochs", "1",
                        "--run-name", "smoke", "--tracking-uri", uri, "--skip-own-test"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    mlflow.set_tracking_uri(uri)
    runs = mlflow.search_runs(experiment_names=["az-ner"])
    assert len(runs) == 1 and "metrics.wikiann_test_f1" in runs.columns


@pytest.mark.slow
def test_run_baseline_logs_metrics(tmp_path):
    import mlflow
    uri = f"sqlite:///{tmp_path}/b.db"
    r = subprocess.run([sys.executable, "-m", "src.run_baseline", "--tracking-uri", uri, "--skip-own-test"],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
    mlflow.set_tracking_uri(uri)
    runs = mlflow.search_runs(experiment_names=["az-ner"])
    assert len(runs) == 1 and 0 < runs.iloc[0]["metrics.wikiann_test_f1"] < 1
