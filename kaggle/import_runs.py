"""Re-log runs from downloaded Kaggle MLflow stores into the local store (experiment az-ner); idempotent."""
import argparse
import sys
from pathlib import Path

from mlflow import MlflowClient

EXPERIMENT = "az-ner"
LOCAL_URI = "sqlite:///mlflow.db"


def import_runs(sources: list[tuple[Path, Path]], dst_uri: str, kernel: str, experiment: str = EXPERIMENT) -> int:
    """sources: (mlflow.db, mlruns dir) pairs. Skips runs whose run_name + source=kaggle already exist."""
    dst = MlflowClient(dst_uri)
    exp = dst.get_experiment_by_name(experiment)
    dst_exp = exp.experiment_id if exp else dst.create_experiment(experiment)
    done = {r.info.run_name for r in dst.search_runs([dst_exp], "tags.source = 'kaggle'", max_results=10000)}
    n = 0
    for db, mlruns in sources:
        src = MlflowClient(f"sqlite:///{Path(db).resolve()}")
        s_exp = src.get_experiment_by_name(experiment)
        if s_exp is None:
            raise SystemExit(f"{db}: no experiment {experiment!r}")
        for r in src.search_runs([s_exp.experiment_id], "attributes.status = 'FINISHED'", max_results=10000):
            name = r.info.run_name
            if name in done:
                continue
            tags = {"mlflow.runName": name, "source": "kaggle", "kaggle_kernel": kernel,
                    "imported_from_run_id": r.info.run_id}
            new = dst.create_run(dst_exp, start_time=r.info.start_time, tags=tags).info.run_id
            for k, v in r.data.params.items():
                dst.log_param(new, k, v)
            for k in r.data.metrics:
                for m in src.get_metric_history(r.info.run_id, k):
                    dst.log_metric(new, k, m.value, m.timestamp, m.step)
            art = Path(mlruns) / s_exp.experiment_id / r.info.run_id / "artifacts"
            if art.is_dir():
                dst.log_artifacts(new, str(art))
            dst.set_terminated(new, "FINISHED", r.info.end_time)
            done.add(name)
            n += 1
    return n


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, required=True, help="unzipped results dir with mlflow*.db files and mlruns/")
    ap.add_argument("--kernel", default="kazimmammadli/az-ner-negatives-train")
    ap.add_argument("--dst-uri", default=LOCAL_URI)
    a = ap.parse_args()
    dbs = sorted(a.results.glob("mlflow*.db"))
    if not dbs:
        sys.exit(f"no mlflow*.db in {a.results}")
    print(f"imported {import_runs([(d, a.results / 'mlruns') for d in dbs], a.dst_uri, a.kernel)} run(s)")
