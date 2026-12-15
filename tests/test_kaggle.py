import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent


def _load(name):
    spec = importlib.util.spec_from_file_location(f"kg_{name}", ROOT / "kaggle" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def _make_fake_resplit(resplit_dir: Path, bd) -> None:
    resplit_dir.mkdir()
    files = {}
    for n in bd.RESPLIT_FILES:
        if n == "MANIFEST.json":
            continue
        p = resplit_dir / n
        p.write_text("z\n" if n.endswith(".conll") else "{}\n")
        files[n] = bd.sha256(p)
    (resplit_dir / "MANIFEST.json").write_text(json.dumps({"files": files}, indent=2) + "\n")


def test_build_dataset_contents_and_manifest(tmp_path):
    bd = _load("build_dataset")
    neg, azw, resplit = tmp_path / "neg", tmp_path / "azw", tmp_path / "resplit"
    neg.mkdir(), azw.mkdir()
    for n in bd.NEG_FILES:
        (neg / n).write_text("x\n")
    for n in bd.AZW_FILES:
        (azw / n).write_text("y\n")
    _make_fake_resplit(resplit, bd)
    out = tmp_path / "out"
    m = bd.build(out, neg, azw, resplit_dir=resplit)
    names = set(m["files"])
    assert "src/train.py" in names and "src/negatives.py" in names and "src/resplit.py" in names
    assert {f"data/negatives/{n}" for n in bd.NEG_FILES} <= names
    assert {f"data/azwikiner/{n}" for n in bd.AZW_FILES} <= names
    assert {f"data/resplit/{n}" for n in bd.RESPLIT_FILES} <= names
    assert not any(x.startswith(("data/annotated", "models", "mlruns", "checkpoints")) or x.endswith(".db") for x in names)
    for rel, h in m["files"].items():
        assert bd.sha256(out / rel) == h
    assert json.loads((out / "MANIFEST.json").read_text()) == m
    meta = json.loads((out / "dataset-metadata.json").read_text())
    assert meta["id"] == "kazimmammadli/az-ner-src" and meta["isPrivate"] is True
    with pytest.raises(SystemExit):
        bd.build(out, neg, azw, resplit_dir=resplit)
    # Corrupted resplit file must fail manifest verification
    (resplit / "test_gold.conll").write_text("tampered\n")
    with pytest.raises(AssertionError):
        bd.build(tmp_path / "out2", neg, azw, resplit_dir=resplit)


def _make_src_store(tmp_path, monkeypatch, name, value):
    import mlflow
    from mlflow import MlflowClient

    d = tmp_path / name
    d.mkdir()
    monkeypatch.chdir(d)  # default artifact root ./mlruns, like on Kaggle
    c = MlflowClient(f"sqlite:///{d}/mlflow.db")
    exp = c.create_experiment("az-ner")
    run = c.create_run(exp, run_name=name)
    c.log_param(run.info.run_id, "seed", "42")
    c.log_metric(run.info.run_id, "val_f1", value)
    f = d / "pred.conll"
    f.write_text("a\tO\n")
    c.log_artifact(run.info.run_id, str(f))
    c.set_terminated(run.info.run_id)
    return d


def test_import_runs_is_idempotent(tmp_path, monkeypatch):
    from mlflow import MlflowClient

    ir = _load("import_runs")
    a = _make_src_store(tmp_path, monkeypatch, "run-a", 0.5)
    b = _make_src_store(tmp_path, monkeypatch, "run-b", 0.7)
    dst = tmp_path / "dst"
    dst.mkdir()
    uri = f"sqlite:///{dst}/mlflow.db"
    MlflowClient(uri).create_experiment("az-ner", artifact_location=str(dst / "art"))
    srcs = [(a / "mlflow.db", a / "mlruns"), (b / "mlflow.db", b / "mlruns")]
    assert ir.import_runs(srcs, uri, "u/k") == 2
    assert ir.import_runs(srcs, uri, "u/k") == 0
    c = MlflowClient(uri)
    runs = c.search_runs([c.get_experiment_by_name("az-ner").experiment_id])
    assert sorted(r.info.run_name for r in runs) == ["run-a", "run-b"]
    r = next(r for r in runs if r.info.run_name == "run-b")
    assert r.data.metrics["val_f1"] == 0.7 and r.data.params["seed"] == "42"
    assert r.data.tags["source"] == "kaggle" and r.data.tags["kaggle_kernel"] == "u/k"
    assert [f.path for f in c.list_artifacts(r.info.run_id)] == ["pred.conll"]


# ---- make_kernel / queue ----

JOBS_A = [{"model": "xlmr", "loss": "plain", "neg_ratio": r, "seed": s} for r in (0.0, 0.10, 0.20) for s in (43, 44)]
JOBS_B = [{"model": m, "loss": l, "neg_ratio": 0.0, "seed": s}
          for m, l in (("mbert", "plain"), ("xlmr", "weighted")) for s in (43, 44)]


def _exec_deal(run_py_text):
    import ast

    tree = ast.parse(run_py_text)
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "deal")
    ns = {}
    exec(ast.get_source_segment(run_py_text, fn), ns)
    return ns["deal"]


def test_make_kernel_files_and_names(tmp_path):
    mk = _load("make_kernel")
    out = mk.make_kernel("example-user", "az-ner-extra-seeds", JOBS_B, tmp_path / "k")
    meta = json.loads((out / "kernel-metadata.json").read_text())
    assert meta["id"] == "example-user/az-ner-extra-seeds" and meta["dataset_sources"] == ["example-user/az-ner-src"]
    assert meta["is_private"] and meta["enable_gpu"] and meta["enable_internet"]
    assert meta["kernel_type"] == "script" and meta["code_file"] == "run.py"
    src = (out / "run.py").read_text()
    compile(src, "run.py", "exec")
    assert "assert n_gpu >= 1" in src and "--skip-own-test" in src and "--save-model" in src
    assert "bert-base-multilingual-cased" in src and '"mbert"' in src
    assert mk.run_name(JOBS_A[2]) == "kaggle-xlmr-plain-s43-neg10"
    assert mk.run_name(JOBS_A[0]) == "kaggle-xlmr-plain-s43-neg0"
    assert mk.run_name(JOBS_B[3]) == "kaggle-xlmr-weighted-s44-neg0"
    with pytest.raises(AssertionError):
        mk.render_run_py(JOBS_A + JOBS_A[:1])  # duplicate run name
    with pytest.raises(AssertionError):
        mk.render_run_py([{"model": "x", "loss": "plain", "neg_ratio": 0.0, "seed": 1}])


def test_committed_kernels_match_generator_and_balance():
    mk = _load("make_kernel")
    jobs_extra = json.loads((ROOT / "kaggle" / "kernels" / "az-ner-extra.jobs.json").read_text())
    for slug, jobs in (("az-ner-neg-seeds", JOBS_A), ("az-ner-extra", jobs_extra)):
        d = ROOT / "kaggle" / "kernels" / slug
        assert (d / "run.py").read_text() == mk.render_run_py(jobs)
        assert json.loads((d / "kernel-metadata.json").read_text())["id"] == f"kazimmammadli/{slug}"
        deal = _exec_deal((d / "run.py").read_text())
        q = deal(jobs, 2)
        assert sorted(map(mk.run_name, q[0] + q[1])) == sorted(map(mk.run_name, jobs))
        if slug == "az-ner-neg-seeds":
            for g in q:
                assert sorted(j["neg_ratio"] for j in g) == [0.0, 0.1, 0.2]
        else:
            assert [len(g) for g in q] == [3, 3]
        assert deal(jobs, 1) == [jobs]


def test_deal_balanced_round_robin():
    mk = _load("make_kernel")
    q = mk.deal(list(range(7)), 3)
    assert q == [[0, 3, 6], [1, 4], [2, 5]]


def test_make_kernel_cli(tmp_path):
    mk = _load("make_kernel")
    jf = tmp_path / "j.json"
    jf.write_text(json.dumps(JOBS_B))
    import sys

    old = sys.argv
    sys.argv = ["x", "--user", "u", "--slug", "s", "--jobs", str(jf), "--out", str(tmp_path / "o")]
    try:
        mk.main()
    finally:
        sys.argv = old
    assert json.loads((tmp_path / "o" / "kernel-metadata.json").read_text())["id"] == "u/s"


SECRET = "KGAT_supersecret123"


@pytest.fixture
def qmod(tmp_path, monkeypatch):
    q = _load("kernel_queue")
    monkeypatch.setattr(q, "LOG_FILE", tmp_path / "logs" / "q.log")
    monkeypatch.setattr(q, "OUT_ROOT", tmp_path / "out")
    monkeypatch.delenv("KAGGLE_API_TOKEN", raising=False)
    return q


def _fake(calls, statuses, fail=()):
    def run_kaggle(args, env):
        calls.append((args, env.get("KAGGLE_API_TOKEN")))
        if args[1] == "push":
            return (1, f"boom {SECRET}") if args[3].endswith(tuple(fail)) else (0, "Kernel version pushed")
        if args[1] == "status":
            slug = args[2]
            st = statuses[slug].pop(0) if len(statuses[slug]) > 1 else statuses[slug][0]
            return 0, f'{slug} has status "KernelWorkerStatus.{st}"'
        return 0, "downloaded"
    return run_kaggle


def test_queue_order_push_only_with_dir_and_continue_after_error(qmod, tmp_path, monkeypatch):
    calls = []
    st = {"u/a": ["RUNNING", "COMPLETE"], "u/b": ["ERROR"], "u/c": ["COMPLETE"]}
    monkeypatch.setattr(qmod, "run_kaggle", _fake(calls, st))
    sleeps = []
    q = {"account": "main", "token_file": None,
         "items": [{"slug": "u/a", "dir": None}, {"slug": "u/b", "dir": "kaggle/kernels/b"}, {"slug": "u/c", "dir": "kaggle/kernels/c"}]}
    res = qmod.run_queue(q, 120, sleep=sleeps.append)
    assert res == [("u/a", "complete"), ("u/b", "error"), ("u/c", "complete")]
    pushes = [c[0] for c in calls if c[0][1] == "push"]
    assert len(pushes) == 2 and all("--accelerator" in p and "NvidiaTeslaT4" in p for p in pushes)
    assert pushes[0][3].endswith("kaggle/kernels/b") and pushes[1][3].endswith("kaggle/kernels/c")
    kinds = [(c[0][1], c[0][2] if c[0][1] == "status" else None) for c in calls]
    assert kinds.index(("status", "u/a")) < kinds.index(("status", "u/b")) < kinds.index(("status", "u/c"))
    outs = [c[0] for c in calls if c[0][1] == "output"]
    assert [o[2] for o in outs] == ["u/a", "u/b", "u/c"] and outs[0][4].endswith("out/a")
    assert 120 in sleeps  # polled with the interval
    assert all(c[1] is None for c in calls)  # main account: no token in env


def test_queue_push_failure_skips_to_next(qmod, monkeypatch):
    calls = []
    monkeypatch.setattr(qmod, "run_kaggle", _fake(calls, {"u/b": ["COMPLETE"]}, fail=("x",)))
    monkeypatch.setattr(qmod, "ROOT", Path("/r"))
    q = {"account": "main", "token_file": None,
         "items": [{"slug": "u/a", "dir": "x"}, {"slug": "u/b", "dir": None}]}
    res = qmod.run_queue(q, 1, sleep=lambda s: None)
    assert res == [("u/a", "push-failed"), ("u/b", "complete")]


def test_queue_second_account_token_from_file_never_logged(qmod, tmp_path, monkeypatch, capsys):
    tf = tmp_path / "tok"
    tf.write_text(SECRET + "\n")
    monkeypatch.setenv("KAGGLE_API_TOKEN", "main-token-must-not-leak")
    calls = []
    monkeypatch.setattr(qmod, "run_kaggle", _fake(calls, {"u/b": ["COMPLETE"]}, fail=("p",)))
    q2 = {"account": "second", "token_file": str(tf), "items": [{"slug": "u/a", "dir": "p"}, {"slug": "u/b", "dir": None}]}
    qmod.run_queue(q2, 1, sleep=lambda s: None)
    assert calls and all(c[1] == SECRET for c in calls)
    env_main = qmod.account_env(None)
    assert "KAGGLE_API_TOKEN" not in env_main
    text = (tmp_path / "logs" / "q.log").read_text() + capsys.readouterr().out
    assert "boom" in text and SECRET not in text and "main-token-must-not-leak" not in text


def test_queue_status_failures_and_output_retries(qmod, monkeypatch):
    n = {"status": 0, "output": 0}

    def rk(args, env):
        n[args[1]] += 1
        if args[1] == "status":
            return 1, "net down"
        return 1, "nope"
    monkeypatch.setattr(qmod, "run_kaggle", rk)
    assert qmod.process_item({"slug": "u/a", "dir": None}, {}, [], 1, sleep=lambda s: None) == "status-unavailable"
    assert n["status"] == qmod.MAX_STATUS_FAILS

    def rk2(args, env):
        n[args[1]] += 1
        return (0, 'u/a has status "KernelWorkerStatus.COMPLETE"') if args[1] == "status" else (1, "nope")
    n["output"] = 0
    monkeypatch.setattr(qmod, "run_kaggle", rk2)
    assert qmod.process_item({"slug": "u/a", "dir": None}, {}, [], 1, sleep=lambda s: None) == "complete"
    assert n["output"] == 3


def test_queue_config_valid():
    cfg = json.loads((ROOT / "kaggle" / "queue_main.json").read_text())
    assert [q["account"] for q in cfg] == ["main"]
    assert cfg[0]["token_file"] is None
    for q in cfg:
        for it in q["items"]:
            if it["dir"]:
                assert it["slug"] == json.loads((ROOT / it["dir"] / "kernel-metadata.json").read_text())["id"]


def test_parse_status():
    q = _load("kernel_queue")
    assert q.parse_status('u/error-x has status "KernelWorkerStatus.RUNNING"') == "running"
    assert q.parse_status('x has status "KernelWorkerStatus.CANCEL_ACKNOWLEDGED"') == "cancel"


def test_make_kernel_extended_schema_and_overrides(tmp_path):
    mk = _load("make_kernel")
    jobs = [{
        "model": "xlmr", "loss": "plain", "neg_ratio": 0.0, "seed": 42,
        "batch_size": 32, "run_name": "kaggle-resplit-armC-s42",
        "train_file": "data/resplit/train_gold.conll",
        "val_file": "data/resplit/val_gold.conll",
        "test_files": {"resplit_test": "data/resplit/test_gold.conll"},
    }]
    src = mk.render_run_py(jobs)
    compile(src, "run.py", "exec")
    assert "--batch-size" in src and "--train-file" in src and "--val-file" in src and "--test-files" in src
    assert 'Path(p).parent / "src"' in src
    assert mk.run_name(jobs[0]) == "kaggle-resplit-armC-s42"

    # Validation failures
    for bad in (
        [{**jobs[0], "batch_size": 0}],
        [{**jobs[0], "unknown": 1}],
        [{k: v for k, v in jobs[0].items() if k != "val_file"}],
        [{"model": "xlmr", "loss": "plain", "neg_ratio": 0.0, "seed": 42, "test_files": {"t": "a"}}],
    ):
        with pytest.raises(AssertionError):
            mk.render_run_py(bad)

    # CLI overrides for batch_size and neg_ratio
    jf = tmp_path / "j.json"
    jf.write_text(json.dumps(jobs))
    import sys

    old = sys.argv
    sys.argv = ["x", "--user", "u", "--slug", "s", "--jobs", str(jf), "--out", str(tmp_path / "o"),
                "--batch-size", "16", "--neg-ratio", "0.1"]
    try:
        mk.main()
    finally:
        sys.argv = old
    rendered = (tmp_path / "o" / "run.py").read_text()
    assert '"batch_size": 16' in rendered and '"neg_ratio": 0.1' in rendered


def test_resplit_kernels_match_generator_and_constraints():
    mk = _load("make_kernel")
    slugs = ("az-ner-resplit-bs", "az-ner-resplit-ab", "az-ner-resplit-c", "az-ner-resplit-c-neg")
    for slug in slugs:
        jobs = json.loads((ROOT / "kaggle" / "kernels" / f"{slug}.jobs.json").read_text())
        d = ROOT / "kaggle" / "kernels" / slug
        src = (d / "run.py").read_text()
        assert src == mk.render_run_py(jobs)
        compile(src, f"{slug}/run.py", "exec")
        meta = json.loads((d / "kernel-metadata.json").read_text())
        assert meta["id"] == f"kazimmammadli/{slug}" and meta["is_private"] and meta["enable_gpu"]
        assert meta["dataset_sources"] == ["kazimmammadli/az-ner-src"]
        assert "test_silver" not in src and "val_silver" not in src
        deal = _exec_deal(src)
        q = deal(jobs, 2)
        assert max(len(g) for g in q) <= 3  # comfortably within 12h T4 x2 budget

    # Batch-size check must never touch test_gold.conll
    bs_jobs = json.loads((ROOT / "kaggle" / "kernels" / "az-ner-resplit-bs.jobs.json").read_text())
    assert sorted(j["batch_size"] for j in bs_jobs) == [16, 32]
    assert all("test_gold.conll" not in json.dumps(j) for j in bs_jobs)

    # Arms A & B: 3 seeds each, balanced across 2 GPUs
    ab_jobs = json.loads((ROOT / "kaggle" / "kernels" / "az-ner-resplit-ab.jobs.json").read_text())
    assert len(ab_jobs) == 6
    assert {j["seed"] for j in ab_jobs} == {42, 43, 44}
    assert {j["train_file"] for j in ab_jobs} == {
        "data/resplit/train_matched_silver.conll",
        "data/resplit/train_matched_gold.conll",
    }

    # Arm C and C+neg: 3 seeds each on train_gold.conll
    c_jobs = json.loads((ROOT / "kaggle" / "kernels" / "az-ner-resplit-c.jobs.json").read_text())
    assert [j["seed"] for j in c_jobs] == [42, 43, 44]
    assert all(j["train_file"] == "data/resplit/train_gold.conll" and j["neg_ratio"] == 0.0 for j in c_jobs)

    cn_jobs = json.loads((ROOT / "kaggle" / "kernels" / "az-ner-resplit-c-neg.jobs.json").read_text())
    assert [j["seed"] for j in cn_jobs] == [42, 43, 44]
    assert all(j["train_file"] == "data/resplit/train_gold.conll" and j["neg_ratio"] > 0.0 for j in cn_jobs)


def test_build_dataset_includes_benchmarks_and_verifies_sha(tmp_path):
    bd = _load("build_dataset")
    neg, azw, resplit = tmp_path / "neg", tmp_path / "azw", tmp_path / "resplit"
    neg.mkdir(), azw.mkdir()
    for n in bd.NEG_FILES:
        (neg / n).write_text("x\n")
    for n in bd.AZW_FILES:
        (azw / n).write_text("y\n")
    _make_fake_resplit(resplit, bd)

    out = tmp_path / "out_bench"
    m = bd.build(out, neg, azw, resplit_dir=resplit, bench_dir=bd.BENCH_DIR)
    names = set(m["files"])
    assert {f"data/benchmarks/{n}" for n in bd.BENCH_FILES} <= names
    bench_manifest = json.loads((bd.BENCH_DIR / "MANIFEST.json").read_text(encoding="utf-8"))
    for fname, info in bench_manifest["files"].items():
        assert m["files"][f"data/benchmarks/{fname}"] == info["sha256"]


def test_make_kernel_v2_schema_and_flags():
    mk = _load("make_kernel")
    assert mk.HF_MODELS["xlmr_large"] == "xlm-roberta-large"
    v2_job = {
        "model": "xlmr_large",
        "loss": "plain",
        "neg_ratio": 0.1,
        "seed": 42,
        "run_name": "kaggle-v2-crf-s42",
        "head": "crf",
        "epochs": 5,
        "lr": 2e-5,
        "max_length": 256,
        "grad_accum": 2,
        "lr_scheduler": "cosine",
        "weight_decay": 0.01,
        "normalize_homoglyphs": True,
        "org_oversample": 2,
        "hard_empty_oversample": 2,
        "case_aug_lower": 0.15,
        "case_aug_upper": 0.1,
        "quote_aug": 0.2,
        "train_file": "data/resplit/train_gold.conll",
        "val_file": "data/resplit/val_gold.conll",
        "gen_val_file": "data/benchmarks/generalization_val.jsonl",
        "gen_test_file": "data/benchmarks/generalization_test.jsonl",
    }
    src = mk.render_run_py([v2_job])
    compile(src, "run.py", "exec")
    import ast
    tree = ast.parse(src)
    jobs_assign = next(
        n for n in tree.body
        if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "JOBS" for t in n.targets)
    )
    parsed_jobs = ast.literal_eval(jobs_assign.value)
    assert parsed_jobs[0]["normalize_homoglyphs"] is True
    for slug in ("az-ner-v2-base-crf", "az-ner-v2-large-crf"):
        jobs = json.loads((ROOT / "kaggle" / "kernels" / f"{slug}.jobs.json").read_text())
        ksrc = (ROOT / "kaggle" / "kernels" / slug / "run.py").read_text()
        assert ksrc == mk.render_run_py(jobs)
        ktree = ast.parse(ksrc)
        kassign = next(
            n for n in ktree.body
            if isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "JOBS" for t in n.targets)
        )
        assert ast.literal_eval(kassign.value) == mk.validate(jobs)
    for flag in (
        "--head", "--epochs", "--lr", "--max-length", "--grad-accum",
        "--lr-scheduler", "--weight-decay", "--normalize-homoglyphs",
        "--org-oversample", "--hard-empty-oversample",
        "--case-aug-lower", "--case-aug-upper", "--quote-aug",
        "--gen-val-file", "--gen-test-file",
    ):
        assert flag in src

    for bad in (
        [{**v2_job, "head": "crf", "loss": "weighted"}],
        [{**v2_job, "epochs": 0}],
        [{**v2_job, "lr": 0.0}],
        [{**v2_job, "max_length": 0}],
        [{**v2_job, "grad_accum": 0}],
        [{**v2_job, "lr_scheduler": "poly"}],
        [{**v2_job, "weight_decay": -0.1}],
        [{**v2_job, "normalize_homoglyphs": "yes"}],
        [{**v2_job, "org_oversample": 0}],
        [{**v2_job, "hard_empty_oversample": 0}],
        [{**v2_job, "case_aug_lower": 1.5}],
        [{**v2_job, "case_aug_upper": -0.1}],
        [{**v2_job, "quote_aug": 1.2}],
    ):
        with pytest.raises(AssertionError):
            mk.render_run_py(bad)
