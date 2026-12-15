"""Build the az-ner-src Kaggle dataset folder: src/, negatives, azWikiNER, resplit, benchmarks, MANIFEST.json.

Upload (manually) with: kaggle datasets create -p <out> --dir-mode zip
"""
import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NEG_DIR = Path(os.environ.get("AZ_NEGATIVES_DIR", str(ROOT / "data/negatives")))
AZW_DIR = ROOT / "data/external/azwikiner/azwikiner-1.0.0/data"
RESPLIT_DIR = ROOT / "data/resplit"
BENCH_DIR = ROOT / "data/benchmarks"
NEG_FILES = [f"az_negatives_{k}.jsonl" for k in ("pool", "validation", "test")]
AZW_FILES = [f"{k}.txt" for k in ("train", "dev", "test")]
RESPLIT_FILES = [
    "train_gold.conll",
    "train_matched_gold.conll",
    "train_matched_silver.conll",
    "val_gold.conll",
    "test_gold.conll",
    "groups.json",
    "MANIFEST.json",
]
BENCH_FILES = ["generalization_val.jsonl", "generalization_test.jsonl", "MANIFEST.json"]
META = {"id": "kazimmammadli/az-ner-src", "title": "az-ner-src", "licenses": [{"name": "other"}], "isPrivate": True}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build(
    out: Path,
    neg_dir: Path = NEG_DIR,
    azw_dir: Path = AZW_DIR,
    src_dir: Path = ROOT / "src",
    resplit_dir: Path | None = RESPLIT_DIR,
    bench_dir: Path | None = None,
) -> dict:
    if out.exists() and any(out.iterdir()):
        raise SystemExit(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)
    (out / "src").mkdir()
    for p in sorted(src_dir.glob("*.py")):
        shutil.copy2(p, out / "src" / p.name)
    for rel, d, names in (("data/negatives", neg_dir, NEG_FILES), ("data/azwikiner", azw_dir, AZW_FILES)):
        (out / rel).mkdir(parents=True)
        for n in names:
            shutil.copy2(d / n, out / rel / n)
    if resplit_dir is not None:
        rm = json.loads((resplit_dir / "MANIFEST.json").read_text(encoding="utf-8"))
        for rel, expected in rm["files"].items():
            assert sha256(resplit_dir / rel) == expected, f"data/resplit/{rel}: sha256 mismatch"
        (out / "data/resplit").mkdir(parents=True)
        for n in RESPLIT_FILES:
            shutil.copy2(resplit_dir / n, out / "data/resplit" / n)
    if bench_dir is not None:
        bm = json.loads((bench_dir / "MANIFEST.json").read_text(encoding="utf-8"))
        for rel, info in bm["files"].items():
            assert sha256(bench_dir / rel) == info["sha256"], f"data/benchmarks/{rel}: sha256 mismatch"
        (out / "data/benchmarks").mkdir(parents=True)
        for n in BENCH_FILES:
            shutil.copy2(bench_dir / n, out / "data/benchmarks" / n)
    files = {p.relative_to(out).as_posix(): sha256(p) for p in sorted(out.rglob("*")) if p.is_file()}
    manifest = {"files": files}
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    (out / "dataset-metadata.json").write_text(json.dumps(META, indent=2) + "\n", encoding="utf-8")
    return manifest


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("out", type=Path)
    a = ap.parse_args()
    m = build(a.out, bench_dir=BENCH_DIR if BENCH_DIR.exists() else None)
    print(f"{len(m['files'])} files -> {a.out}")
