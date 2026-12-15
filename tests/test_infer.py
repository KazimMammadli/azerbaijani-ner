from types import SimpleNamespace

import torch

from src.config import LABEL2ID, LABELS
from src.infer import (
    NERPipeline,
    extract_entities_from_tokens,
    split_sentences_with_offsets,
)
from src.text import tokenize_with_offsets


class _FakeEncoding(dict):
    def __init__(self, input_ids, attention_mask, word_ids_list):
        super().__init__(input_ids=input_ids, attention_mask=attention_mask)
        self._word_ids_list = word_ids_list

    def word_ids(self, batch_index: int = 0):
        return self._word_ids_list[batch_index]


class _WordMapTokenizer:
    def __init__(self, vocab: dict[str, int]):
        self.vocab = vocab

    def __call__(
        self,
        words_batch,
        is_split_into_words=True,
        truncation=True,
        max_length=512,
        padding=True,
        return_tensors="pt",
    ):
        seqs, wids = [], []
        for words in words_batch:
            ids, wid = [1], [None]
            for i, w in enumerate(words):
                if len(ids) >= max_length - 1:
                    break
                ids.append(self.vocab.get(w, 4))
                wid.append(i)
            ids.append(2)
            wid.append(None)
            seqs.append(ids)
            wids.append(wid)
        max_l = max(len(s) for s in seqs)
        p_ids = [s + [0] * (max_l - len(s)) for s in seqs]
        p_m = [[1] * len(s) + [0] * (max_l - len(s)) for s in seqs]
        p_w = [w + [None] * (max_l - len(w)) for w in wids]
        return _FakeEncoding(
            torch.tensor(p_ids, dtype=torch.long),
            torch.tensor(p_m, dtype=torch.long),
            p_w,
        )


class _WordMapModel(torch.nn.Module):
    def __init__(self, id_to_label: dict[int, str]):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))
        self.id_to_label = id_to_label

    @property
    def device(self):
        return self.dummy.device

    def forward(self, input_ids, attention_mask=None):
        bsz, seq_len = input_ids.shape
        out = torch.zeros(bsz, seq_len, len(LABELS), device=input_ids.device)
        for b in range(bsz):
            for t in range(seq_len):
                lab = self.id_to_label.get(int(input_ids[b, t].item()), "O")
                out[b, t, LABEL2ID[lab]] = 20.0
        return SimpleNamespace(logits=out)


def test_split_sentences_respects_initials_abbrevs_and_paragraphs():
    text = (
        "  İ. Əliyev və M. Ə. Sabir 3.5 mln. manat ayırdı. "
        "Prof. Əhmədov Bakı ş. Nizami küç. 5 ünvanında işləyir.\n\n"
        "E.ə. 500-cü ildə baş verdi! Bəs sən?\n"
        "Azərb. Resp. və s. qeyd olundu. Yeni cümlə."
    )
    sents = split_sentences_with_offsets(text)
    for s_str, s, e in sents:
        assert text[s:e] == s_str
    assert [s for s, _, _ in sents] == [
        "İ. Əliyev və M. Ə. Sabir 3.5 mln. manat ayırdı.",
        "Prof. Əhmədov Bakı ş. Nizami küç. 5 ünvanında işləyir.",
        "E.ə. 500-cü ildə baş verdi!",
        "Bəs sən?",
        "Azərb. Resp. və s. qeyd olundu.",
        "Yeni cümlə.",
    ]


def test_extract_entities_from_tokens_strips_quotes_and_brackets():
    text = '«Qarabağ» və "Azərsu" və (Bakı) şəhəri'
    toks = tokenize_with_offsets(text)
    # ['«', 'Qarabağ', '»', 'və', '"', 'Azərsu', '"', 'və', '(', 'Bakı', ')', 'şəhəri']
    labels = ["B-ORG", "I-ORG", "I-ORG", "O", "B-ORG", "I-ORG", "I-ORG", "O", "B-LOC", "I-LOC", "I-LOC", "O"]
    spans = extract_entities_from_tokens(text, toks, labels)
    assert spans == [
        {"text": "Qarabağ", "label": "ORG", "start": 1, "end": 8},
        {"text": "Azərsu", "label": "ORG", "start": 14, "end": 20},
        {"text": "Bakı", "label": "LOC", "start": 26, "end": 30},
    ]
    for sp in spans:
        assert text[sp["start"]:sp["end"]] == sp["text"]


def test_ner_pipeline_end_to_end_homoglyphs_zw_hyphen_quotes_dates():
    vocab = {
        "Оsmаnlı": 99,  # unnormalized must NOT match
        "Osmanlı": 10,
        "SOCAR-ın": 11,
        "Qarabağ": 12,
        "İ": 13,
        "Əliyev": 14,
        "Bakı": 15,
        ".": 16,
    }
    tok = _WordMapTokenizer(vocab)
    model = _WordMapModel(
        {
            10: "B-ORG",
            11: "B-ORG",
            12: "B-ORG",
            13: "B-PER",
            14: "I-PER",
            15: "B-LOC",
            16: "I-PER",  # allowed only after B-PER ("İ"), blocked after O (end of sentence)!
        }
    )
    pipe = NERPipeline(model=model, tokenizer=tok, include_dates=True)

    assert pipe("") == []
    assert pipe("   \n\t ") == []

    text = (
        "İ. Əliyev «Qarabağ» klubu və SOCAR-ın Оsmаnlı şöbəsi haqqında danışdı.\n"
        "Bu hadisə Ba\u200bkı şəhərində 15 may 2024-cü ildə baş verdi."
    )
    spans = pipe(text)
    for sp in spans:
        assert text[sp["start"]:sp["end"]] == sp["text"]
    assert spans == sorted(spans, key=lambda x: x["start"])
    assert [(s["label"], s["text"]) for s in spans] == [
        ("PER", "İ. Əliyev"),
        ("ORG", "Qarabağ"),
        ("ORG", "SOCAR-ın"),
        ("ORG", "Оsmаnlı"),
        ("LOC", "Ba\u200bkı"),
        ("DATE", "15 may 2024-cü ildə"),
    ]

    # When include_dates=False, DATE span is excluded
    no_dates = pipe(text, include_dates=False)
    assert all(s["label"] != "DATE" for s in no_dates)


def test_ner_pipeline_date_overlap_filtered_and_long_unpunctuated_text():
    vocab = {"15": 10, "may": 11, "2024-cü": 12, "ildə": 13, "Bakı": 14}
    tok = _WordMapTokenizer(vocab)
    # Pretend neural model mistakenly tags "may" as ORG -> neural span overlaps date -> date dropped
    model = _WordMapModel({11: "B-ORG", 14: "B-LOC"})
    pipe = NERPipeline(model=model, tokenizer=tok, include_dates=True)

    spans = pipe("15 may 2024-cü ildə")
    assert all(s["label"] != "DATE" for s in spans)

    # >300 words with no punctuation
    long_text = " ".join(["Bakı" if i == 290 else "söz" for i in range(320)])
    long_spans = pipe(long_text, include_dates=False)
    assert len(long_spans) == 1
    assert long_spans[0]["label"] == "LOC" and long_spans[0]["text"] == "Bakı"
    assert long_text[long_spans[0]["start"]:long_spans[0]["end"]] == "Bakı"
