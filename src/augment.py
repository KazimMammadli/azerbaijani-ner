import random

from src.audit import extract_spans
from src.data import Sentence
from src.text import az_lower, az_upper


def has_entity_type(sent: Sentence, typ: str) -> bool:
    """Return True if sentence labels contain at least one span of entity type `typ`."""
    return any(t == typ for t, _, _ in extract_spans(sent[1]))


def is_hard_empty(sent: Sentence) -> bool:
    """Return True if sentence has all-O labels and an uppercase token after position 0."""
    toks, labs = sent
    return all(lab == "O" for lab in labs) and any(t[:1].isupper() for t in toks[1:])


def _repair_iob2(labels: list[str]) -> list[str]:
    """Promote orphan or mismatched I-X tags to B-X so the sequence is valid IOB2."""
    out = list(labels)
    prev_type: str | None = None
    for idx, lab in enumerate(out):
        if lab == "O":
            prev_type = None
        elif lab.startswith("B-"):
            prev_type = lab[2:]
        elif lab.startswith("I-"):
            typ = lab[2:]
            if prev_type != typ:
                out[idx] = f"B-{typ}"
            prev_type = typ
    return out


def dewiki_quotes(
    sent: Sentence,
    quote_pair: tuple[str, str] = ('"', '"'),
) -> Sentence | None:
    """Convert Wikipedia multi-token quote sequences to single quote tokens with O labels."""
    toks, labs = sent
    if "``" not in toks and "''" not in toks:
        return None

    new_toks: list[str] = []
    new_labs: list[str] = []
    i = 0
    n = len(toks)
    while i < n:
        if i + 1 < n and toks[i] == "'" and toks[i + 1] == "''":
            new_toks.append(quote_pair[0])
            new_labs.append("O")
            i += 2
        elif toks[i] == "``":
            new_toks.append(quote_pair[0])
            new_labs.append("O")
            i += 1
        elif i + 1 < n and toks[i] == "''" and toks[i + 1] == "'":
            new_toks.append(quote_pair[1])
            new_labs.append("O")
            i += 2
        elif toks[i] == "''":
            new_toks.append(quote_pair[1])
            new_labs.append("O")
            i += 1
        else:
            new_toks.append(toks[i])
            new_labs.append(labs[i])
            i += 1

    return new_toks, _repair_iob2(new_labs)


def augment_train_set(
    train: list[Sentence],
    *,
    seed: int = 42,
    org_oversample: int = 1,
    hard_empty_oversample: int = 1,
    lower_prob: float = 0.0,
    upper_prob: float = 0.0,
    quote_prob: float = 0.0,
) -> list[Sentence]:
    """Deterministically augment a training set with oversampling, casing, and quote normalization."""
    if org_oversample < 1 or hard_empty_oversample < 1:
        raise ValueError("org_oversample and hard_empty_oversample must be >= 1")
    for name, prob in (
        ("lower_prob", lower_prob),
        ("upper_prob", upper_prob),
        ("quote_prob", quote_prob),
    ):
        if not 0.0 <= prob <= 1.0:
            raise ValueError(f"{name} must be in [0.0, 1.0], got {prob}")

    out: list[Sentence] = [(list(toks), list(labs)) for toks, labs in train]

    for _ in range(org_oversample - 1):
        for toks, labs in train:
            if has_entity_type((toks, labs), "ORG"):
                out.append((list(toks), list(labs)))

    for _ in range(hard_empty_oversample - 1):
        for toks, labs in train:
            if is_hard_empty((toks, labs)):
                out.append((list(toks), list(labs)))

    rng = random.Random(seed)
    n_train = len(train)

    n_lower = min(n_train, round(lower_prob * n_train))
    for toks, labs in rng.sample(train, n_lower):
        out.append(([az_lower(t) for t in toks], list(labs)))

    n_upper = min(n_train, round(upper_prob * n_train))
    for toks, labs in rng.sample(train, n_upper):
        out.append(([az_upper(t) for t in toks], list(labs)))

    q_idxs = [i for i, s in enumerate(train) if dewiki_quotes(s) is not None]
    n_quote = min(len(q_idxs), round(quote_prob * n_train))
    quote_pairs = [('"', '"'), ("«", "»")]
    for k, idx in enumerate(rng.sample(q_idxs, n_quote)):
        converted = dewiki_quotes(train[idx], quote_pair=quote_pairs[k % 2])
        if converted is not None:
            out.append(converted)

    rng.shuffle(out)
    return out
