import json
import random
import re
from pathlib import Path

from src.config import SEED
from src.data import write_conll
from src.text import az_lower, normalize, tokenize

# shortcut: "və s." is always treated as an abbreviation, so a sentence ending in it is not split; fine for news text
_ABBREV = {"prof.", "dr.", "mln.", "mlrd.", "min.", "b.e.", "akad.", "doç.", "və s.", "və b."}
_DATE = re.compile(r"\d{1,2}[./]\d{1,2}[./]\d{4}|\d{4}-c[ıiuü]|\b\d{1,2} (?:yanvar|fevral|mart|aprel|may|iyun|iyul|avqust|sentyabr|oktyabr|noyabr|dekabr)")
_LABELS = {"PER", "ORG", "LOC", "DATE"}


def split_sentences(text: str) -> list[str]:
    out: list[str] = []
    for piece in re.split(r"(?<=[.!?])\s+", text.strip()):
        if out:
            words = out[-1].split()
            if words[-1].lower() in _ABBREV or " ".join(w.lower() for w in words[-2:]) in _ABBREV:
                out[-1] += " " + piece
                continue
        if piece:
            out.append(piece)
    return out


def _challenge_score(text: str) -> int:
    toks = tokenize(text)
    caps = sum(1 for t in toks[1:] if t[:1].isupper())
    return caps + 2 * bool(_DATE.search(text)) + 2 * any(t.isupper() and len(t) >= 2 for t in toks)


def select(cands: list[dict], n: int, challenge_frac: float = 0.2, seed: int = SEED) -> list[dict]:
    rng = random.Random(seed)
    seen, pool = set(), []
    for c in cands:
        key = az_lower(normalize(c["text"]))
        if key not in seen and 5 <= len(tokenize(c["text"])) <= 60:
            seen.add(key)
            pool.append(c)
    rng.shuffle(pool)
    n_chal = round(n * challenge_frac)
    chal = sorted(pool, key=lambda c: -_challenge_score(c["text"]))[:n_chal]  # stable: ties keep shuffled order
    chal_ids = {id(c) for c in chal}
    rest = [c for c in pool if id(c) not in chal_ids]
    by_domain: dict[str, list[dict]] = {}
    for c in rest:
        by_domain.setdefault(c["domain"], []).append(c)
    domains = sorted(by_domain)
    n_rand = min(n - len(chal), len(rest))
    picked: list[dict] = []
    quota = {d: n_rand // len(domains) + (i < n_rand % len(domains)) for i, d in enumerate(domains)} if domains else {}
    for d in domains:
        picked += by_domain[d][:quota[d]]
    leftover = [c for d in domains for c in by_domain[d][quota[d]:]]
    picked += leftover[:n_rand - len(picked)]  # a domain ran short: fill from the others
    return [{**c, "subset": "random"} for c in picked] + [{**c, "subset": "challenge"} for c in chal]


def labelstudio_to_conll(export_json, out) -> None:
    """Task text must be the space-joined tokens (src.text.tokenize), so spans align to whitespace tokens."""
    sents = []
    for task in json.loads(Path(export_json).read_text(encoding="utf-8")):
        if not task.get("annotations") or task["annotations"][0].get("was_cancelled"):
            continue
        text = task["data"]["text"]
        toks = [(m.group(), m.start(), m.end()) for m in re.finditer(r"\S+", text)]
        labels = ["O"] * len(toks)
        for r in task["annotations"][0]["result"]:
            v = r["value"]
            lab = v["labels"][0]
            if lab not in _LABELS:
                raise ValueError(f"unknown label {lab!r}")
            idx = [i for i, (_, s, e) in enumerate(toks) if s < v["end"] and e > v["start"]]
            if not idx or toks[idx[0]][1] != v["start"] or toks[idx[-1]][2] != v["end"]:
                raise ValueError(f"span {v['start']}-{v['end']} not aligned to tokens in {text!r}")
            if any(labels[i] != "O" for i in idx):
                raise ValueError(f"overlapping spans in {text!r}")
            labels[idx[0]] = f"B-{lab}"
            for i in idx[1:]:
                labels[i] = f"I-{lab}"
        sents.append(([t for t, _, _ in toks], labels))
    write_conll(out, sents)
