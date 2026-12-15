import pytest

from src.azwikiner import AZWIKINER_DIR
from src.config import MODELS
from src.data import write_conll
from src.train import load_splits, parse_args


def test_defaults_keep_old_behaviour():
    a = parse_args(["--model", "xlmr"])
    assert a.neg_dir is None and a.neg_ratio == 0.0 and a.save_model is None
    assert a.azwikiner_dir == AZWIKINER_DIR
    assert a.train_file is None and a.val_file is None and a.test_files is None
    assert a.batch_size == 16
    assert a.head == "softmax"
    assert a.max_length == 128
    assert a.grad_accum == 1
    assert a.lr_scheduler == "linear"
    assert a.weight_decay == 0.0
    assert a.normalize_homoglyphs is False
    assert a.org_oversample == 1
    assert a.hard_empty_oversample == 1
    assert a.case_aug_lower == 0.0
    assert a.case_aug_upper == 0.0
    assert a.quote_aug == 0.0
    assert a.gen_val_file is None and a.gen_test_file is None
    assert "xlmr_large" in MODELS and MODELS["xlmr_large"] == "xlm-roberta-large"


def test_neg_ratio_requires_neg_dir(capsys):
    with pytest.raises(SystemExit) as e:
        parse_args(["--model", "xlmr", "--neg-ratio", "0.1"])
    assert e.value.code != 0 and "--neg-dir" in capsys.readouterr().err


@pytest.mark.parametrize("r", ["-0.1", "1.0", "1.5"])
def test_neg_ratio_range(r):
    with pytest.raises(SystemExit):
        parse_args(["--model", "xlmr", "--neg-dir", "x", "--neg-ratio", r])


def test_new_flags_parse(tmp_path):
    a = parse_args(["--model", "xlmr", "--neg-dir", str(tmp_path), "--neg-ratio", "0.2", "--save-model", "m",
                    "--azwikiner-dir", str(tmp_path), "--batch-size", "32"])
    assert a.neg_ratio == 0.2 and str(a.neg_dir) == str(tmp_path) and str(a.save_model) == "m"
    assert a.azwikiner_dir == tmp_path and a.batch_size == 32


def test_v2_flags_parse_and_validate(tmp_path):
    gv = tmp_path / "gv.jsonl"
    gt = tmp_path / "gt.jsonl"
    a = parse_args([
        "--model", "xlmr_large", "--head", "crf", "--max-length", "256",
        "--grad-accum", "2", "--lr-scheduler", "cosine", "--weight-decay", "0.01",
        "--normalize-homoglyphs", "--org-oversample", "3", "--hard-empty-oversample", "2",
        "--case-aug-lower", "0.15", "--case-aug-upper", "0.1", "--quote-aug", "0.2",
        "--gen-val-file", str(gv), "--gen-test-file", str(gt),
    ])
    assert a.model == "xlmr_large" and a.head == "crf" and a.max_length == 256
    assert a.grad_accum == 2 and a.lr_scheduler == "cosine" and a.weight_decay == 0.01
    assert a.normalize_homoglyphs is True
    assert a.org_oversample == 3 and a.hard_empty_oversample == 2
    assert a.case_aug_lower == 0.15 and a.case_aug_upper == 0.1 and a.quote_aug == 0.2
    assert a.gen_val_file == gv and a.gen_test_file == gt

    for bad in (
        ["--model", "xlmr", "--head", "crf", "--loss", "weighted"],
        ["--model", "xlmr", "--max-length", "0"],
        ["--model", "xlmr", "--grad-accum", "0"],
        ["--model", "xlmr", "--weight-decay", "-0.1"],
        ["--model", "xlmr", "--org-oversample", "0"],
        ["--model", "xlmr", "--hard-empty-oversample", "0"],
        ["--model", "xlmr", "--case-aug-lower", "-0.1"],
        ["--model", "xlmr", "--case-aug-upper", "1.1"],
        ["--model", "xlmr", "--quote-aug", "1.5"],
    ):
        with pytest.raises(SystemExit):
            parse_args(bad)


def test_custom_file_flags_parse_and_validate(tmp_path):
    tr, va, te = tmp_path / "tr.conll", tmp_path / "va.conll", tmp_path / "te.conll"
    a = parse_args([
        "--model", "xlmr", "--train-file", str(tr), "--val-file", str(va),
        "--test-files", f"resplit_val={va}", f"resplit_test={te}", "--batch-size", "32",
    ])
    assert a.train_file == tr and a.val_file == va and a.batch_size == 32
    assert a.test_files == [("resplit_val", va), ("resplit_test", te)]

    for bad in (
        ["--model", "xlmr", "--train-file", str(tr)],
        ["--model", "xlmr", "--val-file", str(va)],
        ["--model", "xlmr", "--test-files", f"t={te}"],
        ["--model", "xlmr", "--train-file", str(tr), "--val-file", str(va), "--test-files", "badformat"],
        ["--model", "xlmr", "--train-file", str(tr), "--val-file", str(va), "--test-files", "=x"],
        ["--model", "xlmr", "--train-file", str(tr), "--val-file", str(va), "--test-files", f"a={te}", f"a={va}"],
        ["--model", "xlmr", "--batch-size", "0"],
    ):
        with pytest.raises(SystemExit):
            parse_args(bad)


def test_load_splits_reads_custom_conll_without_wikiann(tmp_path, monkeypatch):
    import src.train as train_mod

    monkeypatch.setattr(train_mod, "load_wikiann", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("should not load wikiann")))
    tr, va, te = tmp_path / "tr.conll", tmp_path / "va.conll", tmp_path / "te.conll"
    write_conll(tr, [(["Bakı", "şəhəri"], ["B-LOC", "O"])])
    write_conll(va, [(["Gəncə"], ["B-LOC"])])
    write_conll(te, [(["Əli"], ["B-PER"])])
    a = parse_args([
        "--model", "xlmr", "--skip-own-test",
        "--train-file", str(tr), "--val-file", str(va), "--test-files", f"gold_test={te}",
    ])
    train_s, val_s, neg_test, sets = load_splits(a)
    assert train_s == [(["Bakı", "şəhəri"], ["B-LOC", "O"])]
    assert val_s == [(["Gəncə"], ["B-LOC"])]
    assert [n for n, _ in sets] == ["gold_test"]
    assert sets[0][1] == [(["Əli"], ["B-PER"])]
    assert neg_test == [(["Əli"], ["B-PER"])]
