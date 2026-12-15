def align_labels(word_ids: list[int | None], word_labels: list[int]) -> list[int]:
    out, prev = [], None
    for w in word_ids:
        out.append(word_labels[w] if w is not None and w != prev else -100)
        prev = w
    return out


def tokenize_and_align(batch: dict, tokenizer, max_length: int = 128) -> dict:
    enc = tokenizer(batch["tokens"], is_split_into_words=True, truncation=True, max_length=max_length)
    out = dict(enc)
    out["labels"] = [align_labels(enc.word_ids(i), tags) for i, tags in enumerate(batch["ner_tags"])]
    return out


def words_from_predictions(word_ids: list[int | None], pred_ids: list[int], n_words: int) -> list[int]:
    # words with no subword (truncated or zero-width) keep 0 = "O"
    out, seen = [0] * n_words, set()
    for w, p in zip(word_ids, pred_ids):
        if w is not None and w not in seen:
            out[w] = p
            seen.add(w)
    return out
