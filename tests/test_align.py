import pytest

from src.align import align_labels, tokenize_and_align, words_from_predictions


def test_first_subword_gets_label_rest_masked():
    assert align_labels([None, 0, 0, 1, None], [3, 5]) == [-100, 3, -100, 5, -100]


def test_special_only_sequence():
    assert align_labels([None, None], []) == [-100, -100]


def test_words_from_predictions_missing_middle_and_tail():
    # word 1 has no subword (zero-width char), word 3 was truncated
    assert words_from_predictions([None, 0, 2, None], [0, 3, 5, 0], n_words=4) == [3, 0, 5, 0]


@pytest.mark.slow
@pytest.mark.parametrize("name", ["xlm-roberta-base", "bert-base-multilingual-cased"])
def test_alignment_lengths_with_real_tokenizers(name):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    out = tokenize_and_align({"tokens": [["Azərbaycanın", "paytaxtı", "Bakıdır"]], "ner_tags": [[3, 0, 5]]}, tok)
    assert len(out["labels"][0]) == len(out["input_ids"][0])
    assert [l for l in out["labels"][0] if l != -100] == [3, 0, 5]


@pytest.mark.slow
def test_zero_width_word_does_not_break_mbert():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")
    out = tokenize_and_align({"tokens": [["a", "​", "Bakı"]], "ner_tags": [[0, 0, 5]]}, tok)
    assert len(out["labels"][0]) == len(out["input_ids"][0])


@pytest.mark.slow
def test_truncation_keeps_lengths_equal():
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("xlm-roberta-base")
    out = tokenize_and_align({"tokens": [["söz"] * 300], "ner_tags": [[0] * 300]}, tok, max_length=128)
    assert len(out["labels"][0]) == len(out["input_ids"][0]) <= 128
