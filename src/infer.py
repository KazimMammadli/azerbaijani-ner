"""Production end-to-end Azerbaijani NER inference on raw text."""

import argparse
import json
import re
from pathlib import Path

from src.audit import extract_spans
from src.dates import extract_date_spans
from src.predict import load_ner_model, predict
from src.text import az_lower, tokenize_with_offsets

_ABBREVS = (
    "prof.", "dr.", "akad.", "dos.", "doç.", "mln.", "mlrd.", "min.",
    "b.e.", "e.ə.", "və s.", "və b.", "ş.", "r.", "küç.", "pr.", "m.", "resp.", "azərb.",
)
_ABBREV_RE = re.compile(
    r"(?:^|(?<!\w))(?:" + "|".join(re.escape(a) for a in _ABBREVS) + r")$"
)
_INITIAL_RE = re.compile(r"(?:^|(?<!\w))[A-ZƏÖÜÇŞĞİa-zəöüçşğı]\.$")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")
_STRIP_BOUNDARY_CHARS = set("\"'«»“”()[]")


def _trim_span(text: str, start: int, end: int) -> tuple[int, int] | None:
    while start < end and text[start].isspace():
        start += 1
    while end > start and text[end - 1].isspace():
        end -= 1
    return (start, end) if start < end else None


def _should_suppress_split(line: str, split_start: int, split_end: int) -> bool:
    if line[split_start - 1] != ".":
        return False
    before = line[:split_start]
    after = line[split_end:]
    if _ABBREV_RE.search(az_lower(before)):
        return True
    if _INITIAL_RE.search(before) and after and after[0].isupper():
        return True
    return False


def split_sentences_with_offsets(text: str) -> list[tuple[str, int, int]]:
    """Split raw Azerbaijani text into (sentence_str, char_start, char_end) without breaking initials/abbrevs."""
    if not text or not text.strip():
        return []
    out: list[tuple[str, int, int]] = []
    for line_match in re.finditer(r"[^\n]+", text):
        line_start, line_end = line_match.start(), line_match.end()
        line = text[line_start:line_end]
        cur = 0
        for m in _SENT_SPLIT_RE.finditer(line):
            if _should_suppress_split(line, m.start(), m.end()):
                continue
            trimmed = _trim_span(text, line_start + cur, line_start + m.start())
            if trimmed is not None:
                s, e = trimmed
                out.append((text[s:e], s, e))
            cur = m.end()
        trimmed = _trim_span(text, line_start + cur, line_end)
        if trimmed is not None:
            s, e = trimmed
            out.append((text[s:e], s, e))
    return out


def extract_entities_from_tokens(
    text: str,
    tok_offsets: list[tuple[str, int, int]],
    labels: list[str],
) -> list[dict]:
    """Convert word-level IOB2 labels and raw token offsets into clean character-offset entity dicts."""
    spans: list[dict] = []
    for typ, w_start, w_end in extract_spans(labels):
        s = tok_offsets[w_start][1]
        e = tok_offsets[w_end - 1][2]
        while s < e and (text[s] in _STRIP_BOUNDARY_CHARS or text[s].isspace()):
            s += 1
        while e > s and (text[e - 1] in _STRIP_BOUNDARY_CHARS or text[e - 1].isspace()):
            e -= 1
        if s < e:
            spans.append({"text": text[s:e], "label": typ, "start": s, "end": e})
    return spans


class NERPipeline:
    """End-to-end Azerbaijani NER pipeline returning character-offset PER/ORG/LOC (and optional DATE) spans."""

    def __init__(
        self,
        model_dir: str | Path = "models/final/az-ner-xlmr",
        *,
        model=None,
        tokenizer=None,
        device: str | None = None,
        include_dates: bool = False,
        constrain_iob2: bool = True,
        normalize_homoglyphs: bool = True,
    ) -> None:
        if (model is None) != (tokenizer is None):
            raise ValueError("model and tokenizer must both be provided or both be None")
        if model is None:
            self.model, self.tokenizer = load_ner_model(model_dir, device=device)
        else:
            self.model, self.tokenizer = model, tokenizer
        self.include_dates = include_dates
        self.constrain_iob2 = constrain_iob2
        self.normalize_homoglyphs = normalize_homoglyphs

    def __call__(self, text: str, *, include_dates: bool | None = None) -> list[dict]:
        if not text or not text.strip():
            return []

        sent_spans = split_sentences_with_offsets(text)
        if not sent_spans:
            return []

        tok_offset_seqs: list[list[tuple[str, int, int]]] = []
        predict_inputs: list[tuple[list[str], list[str]]] = []
        for sent_str, sent_start, _ in sent_spans:
            tok_offs = [
                (tok, sent_start + s, sent_start + e)
                for tok, s, e in tokenize_with_offsets(sent_str)
            ]
            if not tok_offs:
                continue
            tok_offset_seqs.append(tok_offs)
            words = [tok for tok, _, _ in tok_offs]
            predict_inputs.append((words, ["O"] * len(words)))

        if not predict_inputs:
            return []

        pred_seqs = predict(
            self.model,
            self.tokenizer,
            predict_inputs,
            constrain_iob2=self.constrain_iob2,
            normalize_homoglyphs=self.normalize_homoglyphs,
        )

        spans: list[dict] = []
        for tok_offs, pred_labs in zip(tok_offset_seqs, pred_seqs):
            spans.extend(extract_entities_from_tokens(text, tok_offs, pred_labs))

        use_dates = self.include_dates if include_dates is None else include_dates
        if use_dates:
            neural_bounds = [(sp["start"], sp["end"]) for sp in spans]
            for dspan in extract_date_spans(text):
                ds, de = dspan["start"], dspan["end"]
                if all(de <= ns or ds >= ne for ns, ne in neural_bounds):
                    spans.append(dspan)

        spans.sort(key=lambda sp: (sp["start"], sp["end"]))
        return spans


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description="Run Azerbaijani NER inference on raw text.")
    ap.add_argument("--model", default="models/final/az-ner-xlmr")
    src_group = ap.add_mutually_exclusive_group(required=True)
    src_group.add_argument("--text", default=None)
    src_group.add_argument("--file", type=Path, default=None)
    ap.add_argument("--include-dates", action="store_true")
    ap.add_argument("--pretty", action="store_true")
    args = ap.parse_args(argv)

    raw_text = args.text if args.text is not None else args.file.read_text(encoding="utf-8")
    pipe = NERPipeline(args.model, include_dates=args.include_dates)
    spans = pipe(raw_text)
    if args.pretty:
        for sp in spans:
            print(f"{sp['label']}\t{sp['start']}..{sp['end']}\t{sp['text']}")
    else:
        print(json.dumps(spans, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
