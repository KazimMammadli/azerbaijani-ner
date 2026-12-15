import hashlib
import json
import random
from pathlib import Path

from src.audit import exact_overlap, extract_spans
from src.config import SEED
from src.data import Sentence

NEG_SPLITS = ("pool", "validation", "test")


def load_negatives(path) -> list[Sentence]:
    out = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        toks, tags = list(row["tokens"]), list(row["tags"])
        if len(toks) != len(tags) or any(t != "O" for t in tags):
            raise ValueError(f"{path}: sentence {row.get('id')!r} is not entity-free")
        out.append((toks, tags))
    return out


def lowercase_filter(tokens: list[str], labels: list[str]) -> list[str]:
    """Drop predicted spans whose first token starts with a lowercase letter.

    Same rule as az-llm-extractor/src/postprocess.py (starts_lowercase, drop_lowercase_spans).
    """
    if len(tokens) != len(labels):
        raise ValueError("tokens/labels length mismatch")
    out = list(labels)
    for _, s, e in extract_spans(labels):
        c = tokens[s][:1]
        if c and c.isalpha() and c.islower():
            out[s:e] = ["O"] * (e - s)
    return out


def fp_rate(preds: list[list[str]]) -> float:
    """Share of entity-free sentences with >= 1 predicted span (az-llm-extractor/src/negatives.py)."""
    return sum(1 for p in preds if extract_spans(p)) / len(preds) if preds else 0.0


def mix_negatives(train: list[Sentence], negatives: list[Sentence], ratio: float, seed: int = SEED) -> list[Sentence]:
    if not 0 <= ratio < 1:
        raise ValueError(f"ratio must be in [0, 1), got {ratio}")
    if ratio == 0:
        return list(train)
    n_neg = round(ratio / (1 - ratio) * len(train))
    if n_neg > len(negatives):
        raise ValueError(f"need {n_neg} negatives for ratio {ratio}, have {len(negatives)}")
    rng = random.Random(seed)
    mixed = list(train) + rng.sample(negatives, n_neg)
    rng.shuffle(mixed)
    return mixed


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_negative_sets(neg_dir, wikiann_test: list[Sentence]) -> tuple[dict[str, list[Sentence]], dict[str, str]]:
    """Load az_negatives_{pool,validation,test}.jsonl; refuse any exact overlap between them or with WikiANN test."""
    paths = {k: Path(neg_dir) / f"az_negatives_{k}.jsonl" for k in NEG_SPLITS}
    sets = {k: load_negatives(p) for k, p in paths.items()}
    pairs = [("pool", "validation"), ("pool", "test"), ("validation", "test")]
    for a, b in pairs:
        if exact_overlap(sets[a], sets[b]):
            raise ValueError(f"negatives {a}/{b} overlap")
    for k, v in sets.items():
        if exact_overlap(v, wikiann_test):
            raise ValueError(f"negatives {k} overlap with WikiANN test")
    return sets, {k: sha256_file(p) for k, p in paths.items()}
