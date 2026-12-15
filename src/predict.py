import json
from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

from src.align import words_from_predictions
from src.config import ID2LABEL, LABELS
from src.crf import LinearChainCRF, pack_word_tensors, viterbi_iob2_constrained
from src.data import Sentence
from src.text import normalize_tokens


def load_ner_model(model_dir, device: str | None = None):
    """Load an exported NER model, tokenizer, optional CRF head, and inference metadata."""
    model_path = Path(model_dir)
    tok = AutoTokenizer.from_pretrained(str(model_path))
    model = AutoModelForTokenClassification.from_pretrained(str(model_path))
    dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model.to(dev)
    model.eval()

    meta_path = model_path / "ner_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        model.ner_normalize_homoglyphs = bool(meta.get("normalize_homoglyphs", False))
        model.ner_constrain_iob2 = bool(meta.get("constrain_iob2", False))

    crf_path = model_path / "crf.pt"
    if crf_path.is_file():
        state = torch.load(crf_path, map_location=dev, weights_only=True)
        crf = LinearChainCRF(LABELS).to(dev)
        crf.load_state_dict(state["state_dict"] if "state_dict" in state else state)
        crf.eval()
        model.crf = crf

    return model, tok


def _model_device(model) -> torch.device:
    if hasattr(model, "device"):
        return model.device
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


def _decode_batch(
    logits: torch.Tensor,
    enc,
    chunks: list[list[str]],
    crf,
    use_constrain: bool,
) -> list[list[str]]:
    if crf is not None or use_constrain:
        first_subword_mask = torch.zeros(logits.shape[:2], dtype=torch.bool, device=logits.device)
        seen_words: list[list[int]] = []
        for j in range(len(chunks)):
            w_ids = enc.word_ids(j)
            seen: set[int] = set()
            ordered: list[int] = []
            for pos, w_id in enumerate(w_ids):
                if w_id is not None and w_id not in seen:
                    seen.add(w_id)
                    ordered.append(w_id)
                    first_subword_mask[j, pos] = True
            seen_words.append(ordered)

        word_em, word_mask, _ = pack_word_tensors(logits, first_subword_mask)
        if crf is not None:
            decoded_seqs = crf.decode(word_em, word_mask)
        else:
            decoded_seqs = viterbi_iob2_constrained(word_em, word_mask)

        out: list[list[str]] = []
        for j, words in enumerate(chunks):
            out_ids = [0] * len(words)
            for w_id, tag_id in zip(seen_words[j], decoded_seqs[j]):
                out_ids[w_id] = tag_id
            out.append([ID2LABEL[x] for x in out_ids])
        return out

    preds = logits.argmax(-1).tolist()
    return [
        [ID2LABEL[x] for x in words_from_predictions(enc.word_ids(j), preds[j], len(words))]
        for j, words in enumerate(chunks)
    ]


def _predict_word_lists(
    model,
    tokenizer,
    word_lists: list[list[str]],
    batch_size: int,
    max_length: int,
    crf,
    use_constrain: bool,
    dev: torch.device,
) -> list[list[str]]:
    pre_limit = max(16, max_length // 2)
    win_size = max(16, max_length // 3)
    results: list[list[str]] = [[] for _ in word_lists]
    flat_chunks: list[tuple[int, list[str]]] = []

    for s_idx, words in enumerate(word_lists):
        if not words:
            continue
        if len(words) > pre_limit:
            for k in range(0, len(words), win_size):
                flat_chunks.append((s_idx, words[k : k + win_size]))
        else:
            flat_chunks.append((s_idx, words))

    for i in range(0, len(flat_chunks), batch_size):
        batch = flat_chunks[i : i + batch_size]
        chunks = [w for _, w in batch]
        enc = tokenizer(
            chunks,
            is_split_into_words=True,
            truncation=True,
            max_length=max_length,
            padding=True,
            return_tensors="pt",
        )
        with torch.autocast("cuda", enabled=dev.type == "cuda"):
            logits = model(**{k: v.to(dev) for k, v in enc.items()}).logits

        chunk_preds = _decode_batch(logits, enc, chunks, crf, use_constrain)
        attn_lens = enc["attention_mask"].sum(dim=1).tolist()
        for j, (s_idx, words) in enumerate(batch):
            w_ids = enc.word_ids(j)
            non_none = [w for w in w_ids if w is not None]
            truncated = (
                len(words) > 1
                and int(attn_lens[j]) >= max_length
                and (not non_none or max(non_none) < len(words) - 1)
            )
            if truncated:
                sub_win = max(1, min(win_size, len(words) // 2))
                sub_chunks = [words[k : k + sub_win] for k in range(0, len(words), sub_win)]
                sub_preds = _predict_word_lists(
                    model, tokenizer, sub_chunks, batch_size, max_length, crf, use_constrain, dev
                )
                for sp in sub_preds:
                    results[s_idx].extend(sp)
            else:
                results[s_idx].extend(chunk_preds[j])

    return results


@torch.no_grad()
def predict(
    model,
    tokenizer,
    sents: list[Sentence],
    batch_size: int = 32,
    max_length: int = 512,
    *,
    constrain_iob2: bool | None = None,
    normalize_homoglyphs: bool | None = None,
) -> list[list[str]]:
    """Run batched NER prediction with optional homoglyph normalization, CRF/Viterbi decoding, and windowing."""
    model.eval()
    if not sents:
        return []

    use_norm = (
        getattr(model, "ner_normalize_homoglyphs", False)
        if normalize_homoglyphs is None
        else normalize_homoglyphs
    )
    crf = getattr(model, "crf", None)
    use_constrain = (
        getattr(model, "ner_constrain_iob2", False)
        if constrain_iob2 is None
        else constrain_iob2
    )
    dev = _model_device(model)

    word_lists = [normalize_tokens(t) if use_norm else list(t) for t, _ in sents]
    return _predict_word_lists(model, tokenizer, word_lists, batch_size, max_length, crf, use_constrain, dev)
