from pathlib import Path

from src.audit import exact_overlap, extract_spans, template_overlap
from src.data import Sentence, read_conll

AZWIKINER_DIR = Path("data/external/azwikiner/azwikiner-1.0.0/data")
TYPE_MAP = {"PER": "PER", "ORG": "ORG", "LOC": "LOC", "GPE": "LOC", "FAC": "LOC"}


def map_labels(labels: list[str]) -> list[str]:
    out = ["O"] * len(labels)
    for typ, s, e in extract_spans(labels):
        if typ in TYPE_MAP:
            out[s:e] = [f"B-{TYPE_MAP[typ]}"] + [f"I-{TYPE_MAP[typ]}"] * (e - s - 1)
    return out


def map_sents(sents: list[Sentence]) -> list[Sentence]:
    return [(t, map_labels(l)) for t, l in sents]


def load_azwikiner(split: str, mapped: bool = True, directory: Path = AZWIKINER_DIR) -> list[Sentence]:
    sents = read_conll(Path(directory) / f"{split}.txt")
    return map_sents(sents) if mapped else sents


def clean_test(exclude: list[Sentence], directory: Path = AZWIKINER_DIR) -> list[Sentence]:
    test = load_azwikiner("test") if directory == AZWIKINER_DIR else load_azwikiner("test", directory=directory)
    dup = set(exact_overlap(test, exclude)) | set(template_overlap(test, exclude))
    return [s for i, s in enumerate(test) if i not in dup]
