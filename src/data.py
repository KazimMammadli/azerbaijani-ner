from pathlib import Path

from datasets import load_dataset

Sentence = tuple[list[str], list[str]]


def read_conll(path) -> list[Sentence]:
    sents, toks, labs = [], [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines() + [""]:
        if not line.strip():
            if toks:
                sents.append((toks, labs))
            toks, labs = [], []
            continue
        parts = line.split("\t") if "\t" in line else line.rsplit(None, 1)
        if len(parts) != 2:
            raise ValueError(f"bad CoNLL line: {line!r}")
        toks.append(parts[0])
        labs.append(parts[1])
    return sents


def write_conll(path, sents: list[Sentence]) -> None:
    for toks, labs in sents:
        if len(toks) != len(labs):
            raise ValueError("tokens/labels length mismatch")
    blocks = ["\n".join(f"{t}\t{l}" for t, l in zip(*s)) for s in sents]
    Path(path).write_text("\n\n".join(blocks) + "\n", encoding="utf-8")


def load_wikiann(split: str) -> list[Sentence]:
    ds = load_dataset("unimelb-nlp/wikiann", "az", split=split)
    names = ds.features["ner_tags"].feature.names
    return [(list(r["tokens"]), [names[t] for t in r["ner_tags"]]) for r in ds]
