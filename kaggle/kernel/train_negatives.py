"""Kaggle kernel: XLM-R base on WikiANN az, seed 42, plain loss, with 0/10/20% entity-free sentences added.

One process per GPU (CUDA_VISIBLE_DEVICES set per subprocess, never DataParallel). GPU0: neg0 then neg20,
GPU1: neg10. One GPU visible: the three runs go sequentially. Each run has its own sqlite store, merged by
kaggle/import_runs.py on the local machine.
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
WIKIANN_SHA256 = {  # sha256 of json.dumps(load_wikiann(split), ensure_ascii=False)
    "train": "8e9d041bf78a597b750eb6381bb5b99379323877af49aab92e3fd14542b5a537",
    "validation": "6951fcba99b7a75e1291989eed183a78b1ec1f9688cf05c81555e602e90a0821",
    "test": "488d0181ac12546b346edabca9e8f9141ac54bc0cfaa94fe66862963afa31c62",
}
RUNS = {"neg0": 0.0, "neg10": 0.10, "neg20": 0.20}

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers==5.16.1", "datasets==5.0.1",
                "seqeval==1.2.2", "mlflow==3.15.2"], check=True)
subprocess.run([sys.executable, "-c", (
    "import torch, transformers; print('torch', torch.__version__, 'transformers', transformers.__version__);"
    "print([torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())])")], check=True)

manifests = glob.glob("/kaggle/input/**/MANIFEST.json", recursive=True)
assert len(manifests) == 1, manifests
DS = Path(manifests[0]).parent
for rel, sha in json.loads(Path(manifests[0]).read_text())["files"].items():
    got = hashlib.sha256((DS / rel).read_bytes()).hexdigest()
    assert got == sha, f"{rel}: sha256 mismatch"
print("manifest ok:", DS)

shutil.copytree(DS / "src", WORK / "src", dirs_exist_ok=True)
os.chdir(WORK)  # train.py writes checkpoints/ and mlruns/ relative to cwd
(WORK / "logs").mkdir(exist_ok=True)
NEG, AZW = DS / "data/negatives", DS / "data/azwikiner"

# also warms the HF cache before the parallel runs start
CHECK = """
import hashlib, json, sys
from src.data import load_wikiann
exp = json.loads(sys.argv[1])
bad = [k for k in exp if hashlib.sha256(json.dumps(load_wikiann(k), ensure_ascii=False).encode()).hexdigest() != exp[k]]
assert not bad, f"WikiANN drift: {bad}"
print("wikiann ok")
from transformers import AutoModelForTokenClassification, AutoTokenizer
AutoTokenizer.from_pretrained("xlm-roberta-base"); AutoModelForTokenClassification.from_pretrained("xlm-roberta-base", num_labels=7)
print("model cache ok")
"""
subprocess.run([sys.executable, "-c", CHECK, json.dumps(WIKIANN_SHA256)], check=True, env={**os.environ, "PYTHONPATH": str(WORK)})


def run(tag: str, gpu: int) -> None:
    name = f"kaggle-xlmr-plain-s42-{tag}"
    cmd = [sys.executable, "-m", "src.train", "--model", "xlmr", "--loss", "plain", "--seed", "42",
           "--skip-own-test", "--run-name", name, "--tracking-uri", f"sqlite:////kaggle/working/mlflow_{tag}.db",
           "--neg-dir", str(NEG), "--azwikiner-dir", str(AZW), "--neg-ratio", str(RUNS[tag]),
           "--save-model", f"/kaggle/working/models/{name}"]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "PYTHONPATH": str(WORK)}
    log = WORK / "logs" / f"{name}.log"
    with open(log, "w") as f:
        rc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env=env, cwd=WORK).returncode
    shutil.rmtree(WORK / "checkpoints" / name, ignore_errors=True)
    print(f"{name} (gpu {gpu}): rc={rc}", flush=True)
    if rc:
        print("".join(log.read_text(errors="replace").splitlines(True)[-40:]), flush=True)
        raise RuntimeError(f"{name} failed")


n_gpu = len((os.environ.get("CUDA_VISIBLE_DEVICES") or "").split(",")) if os.environ.get("CUDA_VISIBLE_DEVICES") else \
    len([l for l in subprocess.run(["nvidia-smi", "-L"], capture_output=True, text=True).stdout.splitlines() if l.strip()])
print("gpus visible:", n_gpu)
assert n_gpu >= 1, "no GPU visible"
queues = [(0, ["neg0", "neg20"]), (1, ["neg10"])] if n_gpu >= 2 else [(0, ["neg0", "neg10", "neg20"])]
failed: list[str] = []


def work(gpu: int, tags: list[str]) -> None:
    for tag in tags:
        try:
            run(tag, gpu)
        except Exception as e:
            failed.append(str(e))
            return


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
