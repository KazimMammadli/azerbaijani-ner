import json
from types import SimpleNamespace

import pytest
import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import BertConfig, BertForTokenClassification, PreTrainedTokenizerFast

from src.config import ID2LABEL, LABEL2ID, LABELS
from src.crf import LinearChainCRF
from src.predict import load_ner_model, predict


def _is_valid_iob2(labs: list[str]) -> bool:
    prev_type: str | None = None
    for lab in labs:
        if lab == "O":
            prev_type = None
        elif lab.startswith("B-"):
            prev_type = lab[2:]
        elif lab.startswith("I-"):
            if prev_type != lab[2:]:
                return False
        else:
            return False
    return True


class _FakeEncoding(dict):
    def __init__(self, input_ids, attention_mask, word_ids_list):
        super().__init__(input_ids=input_ids, attention_mask=attention_mask)
        self._word_ids_list = word_ids_list

    def word_ids(self, batch_index: int = 0):
        return self._word_ids_list[batch_index]


class _DummyTokenizer:
    def __init__(self, vocab: dict[str, int], multi_subword: set[str] | None = None):
        self.vocab = vocab
        self.multi_subword = multi_subword or set()

    def __call__(
        self,
        words_batch,
        is_split_into_words=True,
        truncation=True,
        max_length=512,
        padding=True,
        return_tensors="pt",
    ):
        seqs = []
        wids = []
        for words in words_batch:
            ids = [1]  # CLS
            wid = [None]
            for w_idx, w in enumerate(words):
                if w == "\u200b":
                    continue
                tok_id = self.vocab.get(w, 4)
                n_sub = 2 if w in self.multi_subword else 1
                for _ in range(n_sub):
                    if truncation and len(ids) >= max_length - 1:
                        break
                    ids.append(tok_id)
                    wid.append(w_idx)
                if truncation and len(ids) >= max_length - 1:
                    break
            ids.append(2)  # SEP
            wid.append(None)
            seqs.append(ids)
            wids.append(wid)
        max_l = max(len(s) for s in seqs)
        padded_ids, padded_mask, padded_wids = [], [], []
        for s, w in zip(seqs, wids):
            pad = max_l - len(s)
            padded_ids.append(s + [0] * pad)
            padded_mask.append([1] * len(s) + [0] * pad)
            padded_wids.append(w + [None] * pad)
        return _FakeEncoding(
            torch.tensor(padded_ids, dtype=torch.long),
            torch.tensor(padded_mask, dtype=torch.long),
            padded_wids,
        )


class _LookupModel(torch.nn.Module):
    def __init__(self, tok_logits: dict[int, list[float]]):
        super().__init__()
        self.dummy = torch.nn.Parameter(torch.zeros(1))
        self.tok_logits = tok_logits

    @property
    def device(self):
        return self.dummy.device

    def forward(self, input_ids, attention_mask=None):
        bsz, seq_len = input_ids.shape
        out = torch.zeros(bsz, seq_len, len(LABELS), device=input_ids.device)
        for b in range(bsz):
            for t in range(seq_len):
                tid = int(input_ids[b, t].item())
                if tid in self.tok_logits:
                    out[b, t] = torch.tensor(self.tok_logits[tid], device=input_ids.device)
        return SimpleNamespace(logits=out)


def _score_vec(label: str, val: float = 50.0) -> list[float]:
    v = [0.0] * len(LABELS)
    v[LABEL2ID[label]] = val
    return v


def test_predict_empty_and_zero_token_sentences():
    tok = _DummyTokenizer({})
    model = _LookupModel({})
    assert predict(model, tok, []) == []
    assert predict(model, tok, [([], [])]) == [[]]


def test_predict_constrain_iob2_and_crf_paths():
    vocab = {"bad": 10, "org": 11, "sub": 12}
    tok = _DummyTokenizer(vocab, multi_subword={"sub"})
    model = _LookupModel(
        {
            10: _score_vec("I-ORG", 100.0),  # invalid orphan I-ORG at start
            11: _score_vec("B-PER", 100.0),
            12: _score_vec("I-ORG", 100.0),  # invalid I-ORG after B-PER
        }
    )
    sents = [(["bad", "org", "sub"], ["O", "O", "O"]), (["\u200b", "org"], ["O", "O"])]

    # Plain unconstrained softmax emits orphan I-ORG
    unconstrained = predict(model, tok, sents)
    assert unconstrained[0][0] == "I-ORG"

    # Viterbi-constrained forbids orphan I-ORG and B-PER -> I-ORG
    constrained = predict(model, tok, sents, constrain_iob2=True)
    assert all(_is_valid_iob2(p) for p in constrained)
    assert constrained[0][1] == "B-PER"
    assert constrained[1][0] == "O"  # 0-subword token defaults to O

    # CRF attached to model overrides plain softmax and enforces IOB2
    model.crf = LinearChainCRF(LABELS)
    crf_preds = predict(model, tok, sents)
    assert all(_is_valid_iob2(p) for p in crf_preds)
    assert crf_preds[0][1] == "B-PER"


def test_predict_normalize_homoglyphs():
    vocab = {"Osmanlı": 10}
    tok = _DummyTokenizer(vocab)
    model = _LookupModel({10: _score_vec("B-ORG", 20.0), 4: _score_vec("O", 20.0)})
    sents = [(["Оsmаnlı"], ["O"])]  # mixed Cyrillic О and а -> OOV (4) unless normalized

    assert predict(model, tok, sents, normalize_homoglyphs=False) == [["O"]]
    assert predict(model, tok, sents, normalize_homoglyphs=True) == [["B-ORG"]]


def test_predict_sliding_window_covers_300_word_sentence():
    vocab = {"Bakı": 10, "şəhər": 11}
    tok = _DummyTokenizer(vocab)
    model = _LookupModel({10: _score_vec("B-LOC", 20.0), 11: _score_vec("O", 20.0)})
    words = ["Bakı" if i % 50 == 0 else "şəhər" for i in range(300)]
    sents = [(words, ["O"] * 300)]

    for constrain in (False, True):
        preds = predict(model, tok, sents, max_length=32, constrain_iob2=constrain)
        assert len(preds) == 1 and len(preds[0]) == 300
        # Word 250 (far beyond max_length=32) must still be predicted as B-LOC, not dropped to O
        assert preds[0][250] == "B-LOC"
        assert preds[0][0] == "B-LOC"
        assert preds[0][299] == "O"


def test_load_ner_model_round_trip_with_crf_and_meta(tmp_path):
    vocab = {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "[PAD]": 3, "Bakı": 4, "və": 5}
    tok_backend = Tokenizer(models.WordLevel(vocab, unk_token="[UNK]"))
    tok_backend.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=tok_backend,
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        pad_token="[PAD]",
    )
    cfg = BertConfig(
        vocab_size=len(vocab),
        hidden_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
        num_labels=len(LABELS),
        id2label=ID2LABEL,
        label2id=LABEL2ID,
    )
    model = BertForTokenClassification(cfg)
    crf = LinearChainCRF(LABELS)
    with torch.no_grad():
        crf.transitions.fill_(0.25)

    model.save_pretrained(tmp_path)
    tok.save_pretrained(tmp_path)
    torch.save({"state_dict": crf.state_dict()}, tmp_path / "crf.pt")
    (tmp_path / "ner_meta.json").write_text(
        json.dumps({"head": "crf", "normalize_homoglyphs": True, "constrain_iob2": True}),
        encoding="utf-8",
    )

    loaded_model, loaded_tok = load_ner_model(tmp_path, device="cpu")
    assert loaded_model.ner_normalize_homoglyphs is True
    assert loaded_model.ner_constrain_iob2 is True
    assert hasattr(loaded_model, "crf")
    assert torch.allclose(loaded_model.crf.transitions, crf.transitions)

    out = predict(loaded_model, loaded_tok, [(["Bakı", "və"], ["O", "O"])])
    assert len(out) == 1 and len(out[0]) == 2 and _is_valid_iob2(out[0])
