"""Local sequential Kaggle kernel queue, one thread per account.

Usage: python kaggle/kernel_queue.py [--config kaggle/queue_main.json] [--interval 120]
Per item: push the kernel dir (if set), poll status until complete/error/cancel, download the outputs, continue.
The second account authenticates through the KAGGLE_API_TOKEN env var (read from token_file); the token is never
printed or logged and is scrubbed from every logged string.
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
KAGGLE = shutil.which("kaggle") or "kaggle"
LOG_FILE = ROOT / "logs" / "kaggle_queue.log"
OUT_ROOT = ROOT / "kaggle_outputs"
ACCELERATOR = "NvidiaTeslaT4"
TERMINAL = ("complete", "error", "cancel")  # status text is lower-cased; covers cancel_acknowledged
MAX_STATUS_FAILS = 30  # consecutive failing status calls before the item is treated as errored
_lock = threading.Lock()


def scrub(text: str, secrets) -> str:
    for s in secrets:
        if s:
            text = text.replace(s, "***")
    return text


def log(msg: str, secrets=()) -> None:
    line = f"{datetime.now():%Y-%m-%d %H:%M:%S} {scrub(msg, secrets)}"
    with _lock:
        print(line, flush=True)
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with open(LOG_FILE, "a") as f:
            f.write(line + "\n")


def account_env(token_file) -> dict:
    env = {k: v for k, v in os.environ.items() if k != "KAGGLE_API_TOKEN"}
    if token_file:
        env["KAGGLE_API_TOKEN"] = Path(token_file).expanduser().read_text().strip()
    return env


def run_kaggle(args: list, env: dict) -> tuple:
    """Run the kaggle CLI; returns (returncode, combined output). The only place that spawns a process."""
    p = subprocess.run([KAGGLE, *args], env=env, capture_output=True, text=True)
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def parse_status(out: str) -> str:
    m = re.search(r'has status "?([^"\n]+)', out)
    low = (m.group(1) if m else out).lower()  # only the status word, so a slug like "x-error" cannot match
    for t in TERMINAL:
        if t in low:
            return t
    return "running"


def process_item(item: dict, env: dict, secrets, interval: float, sleep=time.sleep) -> str:
    slug = item["slug"]
    name = slug.split("/")[-1]
    L = lambda m: log(f"[{slug}] {m}", secrets)
    if item.get("dir"):
        d = Path(item["dir"])
        d = d if d.is_absolute() else ROOT / d
        L(f"push {d}")
        rc, out = run_kaggle(["kernels", "push", "-p", str(d), "--accelerator", ACCELERATOR], env)
        L(f"push rc={rc}: {out.strip()[-300:]}")
        if rc:
            return "push-failed"
    else:
        L("already running, waiting")
    fails = 0
    while True:
        rc, out = run_kaggle(["kernels", "status", slug], env)
        if rc:
            fails += 1
            L(f"status call failed ({fails}): {out.strip()[-200:]}")
            if fails >= MAX_STATUS_FAILS:
                return "status-unavailable"
        else:
            fails = 0
            st = parse_status(out)
            L(f"status: {out.strip()[-120:]}")
            if st != "running":
                break
        sleep(interval)
    target = OUT_ROOT / name
    target.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 4):
        rc, out = run_kaggle(["kernels", "output", slug, "-p", str(target)], env)
        if rc == 0:
            L(f"outputs downloaded to {target}")
            break
        L(f"output download failed (attempt {attempt}): {out.strip()[-200:]}")
        sleep(min(interval, 30))
    else:
        L("giving up on output download")
    L(f"final status: {st}")
    return st


def run_queue(q: dict, interval: float, sleep=time.sleep) -> list:
    env = account_env(q.get("token_file"))
    secrets = [env.get("KAGGLE_API_TOKEN")] if q.get("token_file") else []
    results = []
    for item in q["items"]:
        try:
            results.append((item["slug"], process_item(item, env, secrets, interval, sleep)))
        except Exception as e:  # keep the queue going
            log(f"[{item['slug']}] exception: {type(e).__name__}: {e}", secrets)
            results.append((item["slug"], "exception"))
    log(f"queue {q['account']} done: {results}", secrets)
    return results


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "kaggle" / "queue_main.json"))
    ap.add_argument("--interval", type=float, default=120)
    a = ap.parse_args(argv)
    queues = json.loads(Path(a.config).read_text())
    threads = [threading.Thread(target=run_queue, args=(q, a.interval)) for q in queues]
    [t.start() for t in threads]
    [t.join() for t in threads]
    log("all queues done")
    return 0


if __name__ == "__main__":
    sys.exit(main())
