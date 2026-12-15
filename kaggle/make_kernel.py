"""Generate a Kaggle script kernel (metadata + run.py) for a list of training jobs.

Usage: python kaggle/make_kernel.py --user USER --slug SLUG --jobs JOBS.json --out DIR
A job is {"model": "xlmr"|"xlmr_large"|"mbert", "loss": "plain"|"weighted", "neg_ratio": float, "seed": int}
with optional fields: "run_name", "batch_size", "train_file", "val_file", "test_files" ({name: rel_path}),
"head", "epochs", "lr", "max_length", "grad_accum", "lr_scheduler", "weight_decay",
"normalize_homoglyphs", "org_oversample", "hard_empty_oversample", "case_aug_lower",
"case_aug_upper", "quote_aug", "gen_val_file", "gen_test_file".
The jobs are embedded as a literal in run.py (Kaggle uploads only the code file). The logic mirrors
kaggle/kernel/train_negatives.py, except that a failing run does not stop the
other runs on the same GPU.
"""
import argparse
import inspect
import json
from pathlib import Path

HF_MODELS = {
    "xlmr": "xlm-roberta-base",
    "xlmr_large": "xlm-roberta-large",
    "mbert": "bert-base-multilingual-cased",
}
LOSSES = ("plain", "weighted")
HEADS = ("softmax", "crf")
SCHEDULERS = ("linear", "cosine")
REQUIRED_KEYS = {"model", "loss", "neg_ratio", "seed"}
OPTIONAL_KEYS = {
    "run_name", "batch_size", "train_file", "val_file", "test_files",
    "head", "epochs", "lr", "max_length", "grad_accum", "lr_scheduler",
    "weight_decay", "normalize_homoglyphs", "org_oversample",
    "hard_empty_oversample", "case_aug_lower", "case_aug_upper",
    "quote_aug", "gen_val_file", "gen_test_file",
}
WIKIANN_SHA256 = {  # sha256 of json.dumps(load_wikiann(split), ensure_ascii=False)
    "train": "8e9d041bf78a597b750eb6381bb5b99379323877af49aab92e3fd14542b5a537",
    "validation": "6951fcba99b7a75e1291989eed183a78b1ec1f9688cf05c81555e602e90a0821",
    "test": "488d0181ac12546b346edabca9e8f9141ac54bc0cfaa94fe66862963afa31c62",
}


def run_name(job: dict) -> str:
    if "run_name" in job:
        return job["run_name"]
    return f"kaggle-{job['model']}-{job['loss']}-s{job['seed']}-neg{round(job['neg_ratio'] * 100)}"


def deal(jobs: list, n_gpu: int) -> list:
    """Round-robin the jobs over the GPUs in the given order; returns one job list per GPU."""
    return [jobs[g::n_gpu] for g in range(n_gpu)]


def validate(jobs: list) -> list:
    out = []
    for j in jobs:
        keys = set(j)
        assert REQUIRED_KEYS <= keys <= (REQUIRED_KEYS | OPTIONAL_KEYS), j
        assert j["model"] in HF_MODELS and j["loss"] in LOSSES, j
        assert 0.0 <= float(j["neg_ratio"]) < 1.0, j
        norm = {"model": j["model"], "loss": j["loss"], "neg_ratio": float(j["neg_ratio"]), "seed": int(j["seed"])}
        if "run_name" in j:
            assert isinstance(j["run_name"], str) and j["run_name"].strip(), j
            norm["run_name"] = j["run_name"]
        for int_pos_key in ("batch_size", "epochs", "max_length", "grad_accum"):
            if int_pos_key in j:
                assert int(j[int_pos_key]) > 0, j
                norm[int_pos_key] = int(j[int_pos_key])
        if "head" in j:
            assert j["head"] in HEADS, j
            assert not (j["head"] == "crf" and j["loss"] == "weighted"), j
            norm["head"] = j["head"]
        if "lr" in j:
            assert float(j["lr"]) > 0.0, j
            norm["lr"] = float(j["lr"])
        if "lr_scheduler" in j:
            assert j["lr_scheduler"] in SCHEDULERS, j
            norm["lr_scheduler"] = j["lr_scheduler"]
        if "weight_decay" in j:
            assert float(j["weight_decay"]) >= 0.0, j
            norm["weight_decay"] = float(j["weight_decay"])
        if "normalize_homoglyphs" in j:
            assert isinstance(j["normalize_homoglyphs"], bool), j
            norm["normalize_homoglyphs"] = j["normalize_homoglyphs"]
        for os_key in ("org_oversample", "hard_empty_oversample"):
            if os_key in j:
                assert int(j[os_key]) >= 1, j
                norm[os_key] = int(j[os_key])
        for prob_key in ("case_aug_lower", "case_aug_upper", "quote_aug"):
            if prob_key in j:
                val = float(j[prob_key])
                assert 0.0 <= val <= 1.0, j
                norm[prob_key] = val
        assert ("train_file" in j) == ("val_file" in j), j
        if "train_file" in j:
            assert isinstance(j["train_file"], str) and j["train_file"], j
            assert isinstance(j["val_file"], str) and j["val_file"], j
            norm["train_file"] = j["train_file"]
            norm["val_file"] = j["val_file"]
        if "test_files" in j:
            assert "train_file" in j, j
            tf = j["test_files"]
            assert isinstance(tf, dict) and tf and all(isinstance(k, str) and k and isinstance(v, str) and v for k, v in tf.items()), j
            norm["test_files"] = dict(tf)
        for gen_key in ("gen_val_file", "gen_test_file"):
            if gen_key in j:
                assert isinstance(j[gen_key], str) and j[gen_key], j
                norm[gen_key] = j[gen_key]
        out.append(norm)
    names = [run_name(j) for j in out]
    assert out and len(set(names)) == len(names), f"empty or duplicate run names: {names}"
    return out


TEMPLATE = '''"""Generated by kaggle/make_kernel.py: do not edit by hand. Jobs are embedded below.

One process per GPU (CUDA_VISIBLE_DEVICES set per subprocess, never DataParallel). Jobs are dealt round-robin over
the GPUs; with one GPU they run sequentially. A failing run does not stop the others. Each run has its own sqlite
MLflow store, merged by kaggle/import_runs.py on the local machine.
"""
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import zipfile
from pathlib import Path

WORK = Path("/kaggle/working")
WIKIANN_SHA256 = __WIKIANN__
HF_MODELS = __HF__
JOBS = __JOBS__
USED_MODELS = sorted({HF_MODELS[j["model"]] for j in JOBS})
USES_WIKIANN = any("train_file" not in j for j in JOBS)

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.16.1", "datasets==5.0.1",
                "seqeval==1.2.2", "mlflow==3.15.2"], check=True)
subprocess.run([sys.executable, "-c", (
    "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__);"
    "print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])")], check=True)

manifests = [p for p in glob.glob("/kaggle/input/**/MANIFEST.json", recursive=True) if (Path(p).parent / "src").is_dir()]
assert len(manifests) == 1, manifests
DS = Path(manifests[0]).parent
for rel, sha in json.loads(Path(manifests[0]).read_text())["files"].items():
    got = hashlib.sha256((DS / rel).read_bytes()).hexdigest()
    assert got == sha, f"{rel}: sha256 mismatch"
print("manifest ok:", DS)

for j in JOBS:
    if "train_file" in j:
        for rel in (j["train_file"], j["val_file"], *j.get("test_files", {}).values()):
            assert (DS / rel).is_file(), f"missing dataset file: {rel}"
    for gen_key in ("gen_val_file", "gen_test_file"):
        if gen_key in j:
            assert (DS / j[gen_key]).is_file(), f"missing dataset file: {j[gen_key]}"

shutil.copytree(DS / "src", WORK / "src", dirs_exist_ok=True)
os.chdir(WORK)  # train.py writes checkpoints/ and mlruns/ relative to cwd
(WORK / "logs").mkdir(exist_ok=True)
NEG, AZW = DS / "data/negatives", DS / "data/azwikiner"

# also warms the HF cache (only the models the jobs use) before the parallel runs start
CHECK = """
import hashlib, json, sys
if sys.argv[3] == "1":
    from src.data import load_wikiann
    exp = json.loads(sys.argv[1])
    bad = [k for k in exp if hashlib.sha256(json.dumps(load_wikiann(k), ensure_ascii=False).encode()).hexdigest() != exp[k]]
    assert not bad, f"WikiANN drift: {bad}"
    print("wikiann ok")
from transformers import AutoModelForTokenClassification, AutoTokenizer
for m in json.loads(sys.argv[2]):
    AutoTokenizer.from_pretrained(m); AutoModelForTokenClassification.from_pretrained(m, num_labels=7)
print("model cache ok")
"""
subprocess.run([sys.executable, "-c", CHECK, json.dumps(WIKIANN_SHA256), json.dumps(USED_MODELS),
                "1" if USES_WIKIANN else "0"], check=True, env={**os.environ, "PYTHONPATH": str(WORK)})


def run_name(job: dict) -> str:
    if "run_name" in job:
        return job["run_name"]
    return f"kaggle-{job['model']}-{job['loss']}-s{job['seed']}-neg{round(job['neg_ratio'] * 100)}"


__DEAL__


def run(job: dict, gpu: int) -> None:
    name = run_name(job)
    cmd = [sys.executable, "-m", "src.train", "--model", job["model"], "--loss", job["loss"], "--seed", str(job["seed"]),
           "--skip-own-test", "--run-name", name, "--tracking-uri", f"sqlite:////kaggle/working/mlflow_{name}.db",
           "--neg-dir", str(NEG), "--azwikiner-dir", str(AZW), "--neg-ratio", str(job["neg_ratio"]),
           "--save-model", f"/kaggle/working/models/{name}"]
    for key, flag in (
        ("batch_size", "--batch-size"),
        ("head", "--head"),
        ("epochs", "--epochs"),
        ("lr", "--lr"),
        ("max_length", "--max-length"),
        ("grad_accum", "--grad-accum"),
        ("lr_scheduler", "--lr-scheduler"),
        ("weight_decay", "--weight-decay"),
        ("org_oversample", "--org-oversample"),
        ("hard_empty_oversample", "--hard-empty-oversample"),
        ("case_aug_lower", "--case-aug-lower"),
        ("case_aug_upper", "--case-aug-upper"),
        ("quote_aug", "--quote-aug"),
    ):
        if key in job:
            cmd += [flag, str(job[key])]
    if job.get("normalize_homoglyphs"):
        cmd += ["--normalize-homoglyphs"]
    if "train_file" in job:
        cmd += ["--train-file", str(DS / job["train_file"]), "--val-file", str(DS / job["val_file"])]
        if job.get("test_files"):
            cmd += ["--test-files", *[f"{k}={DS / v}" for k, v in job["test_files"].items()]]
    if "gen_val_file" in job:
        cmd += ["--gen-val-file", str(DS / job["gen_val_file"])]
    if "gen_test_file" in job:
        cmd += ["--gen-test-file", str(DS / job["gen_test_file"])]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONPATH": str(WORK)}
    log = WORK / "logs" / f"{name}.log"
    with open(log, "w") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=WORK).returncode
    shutil.rmtree(WORK / "checkpoints" / name, ignore_errors=True)
    print(f"{name} (gpu {gpu}): rc={rc}", flush=True)
    if rc:
        print("".join(log.read_text(errors="replace").splitlines(True)[-40:]), flush=True)
        raise RuntimeError(f"{name} failed")


n_gpu = len((os.environ.get("CUDA_VISIBLE_DEVICES") or "").split(",")) if os.environ.get("CUDA_VISIBLE_DEVICES") else \\
    len([l for l in subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.splitlines() if l.strip()])
print("gpus visible:", n_gpu)
assert n_gpu >= 1, "no GPU visible (account GPU access?)"
queues = list(enumerate(deal(JOBS, n_gpu)))
print("plan:", {g: [run_name(j) for j in js] for g, js in queues}, flush=True)
failed: list[str] = []


def work(gpu: int, jobs: list) -> None:
    for job in jobs:  # runs are independent: a failure does not stop the next one
        try:
            run(job, gpu)
        except Exception as e:
            failed.append(str(e))


threads = [threading.Thread(target=work, args=q) for q in queues]
[t.start() for t in threads]
[t.join() for t in threads]

with zipfile.ZipFile(WORK / "results.zip", "w", zipfile.ZIP_DEFLATED) as z:
    for p in [*WORK.glob("mlflow_*.db"), *(WORK / "mlruns").rglob("*"), *(WORK / "logs").rglob("*")]:
        if p.is_file():
            z.write(p, p.relative_to(WORK))
print("results.zip written")
if failed:
    sys.exit("FAILED: " + "; ".join(failed))
'''


def _py_lit(v) -> str:
    if isinstance(v, bool):
        return "True" if v else "False"
    if v is None:
        return "None"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{json.dumps(k)}: {_py_lit(val)}" for k, val in v.items()) + "}"
    if isinstance(v, list):
        return "[" + ", ".join(_py_lit(x) for x in v) + "]"
    return json.dumps(v)


def render_run_py(jobs: list) -> str:
    jobs = validate(jobs)
    jobs_lit = "[\n" + "".join(f"    {_py_lit(j)},\n" for j in jobs) + "]"
    return (TEMPLATE.replace("__WIKIANN__", json.dumps(WIKIANN_SHA256, indent=4))
            .replace("__HF__", json.dumps(HF_MODELS)).replace("__JOBS__", jobs_lit)
            .replace("__DEAL__", inspect.getsource(deal).rstrip()))


def make_kernel(user: str, slug: str, jobs: list, out_dir) -> Path:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "id": f"{user}/{slug}", "title": slug, "code_file": "run.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_internet": True,
        "dataset_sources": [f"{user}/az-ner-src"], "competition_sources": [], "kernel_sources": [],
    }
    (out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2) + "\n")
    (out / "run.py").write_text(render_run_py(jobs))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--user", required=True)
    ap.add_argument("--slug", required=True)
    ap.add_argument("--jobs", required=True, help="JSON file: list of jobs")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=None, help="Override batch_size on all jobs")
    ap.add_argument("--neg-ratio", type=float, default=None, help="Override neg_ratio on all jobs")
    a = ap.parse_args()
    jobs = json.loads(Path(a.jobs).read_text())
    for j in jobs:
        if a.batch_size is not None:
            j["batch_size"] = a.batch_size
        if a.neg_ratio is not None:
            j["neg_ratio"] = a.neg_ratio
    out = make_kernel(a.user, a.slug, jobs, a.out)
    print("wrote", out)


if __name__ == "__main__":
    main()
