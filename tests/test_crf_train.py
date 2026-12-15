import json

import torch
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import (
    AutoModelForTokenClassification,
    BertConfig,
    BertForTokenClassification,
    DataCollatorForTokenClassification,
    PreTrainedTokenizerFast,
    TrainingArguments,
)

from src.config import ID2LABEL, LABEL2ID, LABELS
from src.crf import LinearChainCRF
from src.predict import load_ner_model, predict
from src.train import CRFTrainer, compute_metrics, to_dataset


def _tiny_tok_and_model():
    vocab = {"[UNK]": 0, "[CLS]": 1, "[SEP]": 2, "[PAD]": 3, "Bakı": 4, "və": 5, "SOCAR": 6, "Əli": 7}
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
    model.crf = LinearChainCRF(LABELS)
    return tok, model


def test_to_dataset_normalizes_homoglyphs():
    tok, _ = _tiny_tok_and_model()
    sents = [(["Оsmаnlı", "Bakı"], ["B-ORG", "B-LOC"])]
    ds_raw = to_dataset(sents, tok, max_length=16, normalize_homoglyphs=False)
    ds_norm = to_dataset(sents, tok, max_length=16, normalize_homoglyphs=True)
    assert len(ds_raw) == 1 and len(ds_norm) == 1
    assert len(ds_norm[0]["input_ids"]) == len(ds_norm[0]["labels"])


def test_crf_trainer_forward_eval_and_save_reload(tmp_path):
    tok, model = _tiny_tok_and_model()
    sents = [
        (["Bakı", "və", "SOCAR"], ["B-LOC", "O", "B-ORG"]),
        (["Əli", "və", "Bakı"], ["B-PER", "O", "B-LOC"]),
    ] * 4
    train_ds = to_dataset(sents, tok, max_length=32)
    val_ds = to_dataset(sents[:2], tok, max_length=32)

    args = TrainingArguments(
        output_dir=str(tmp_path / "ckpt"),
        num_train_epochs=2,
        per_device_train_batch_size=4,
        per_device_eval_batch_size=4,
        learning_rate=1e-3,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        report_to="none",
        use_cpu=True,
    )
    trainer = CRFTrainer(
        model=model,
        args=args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        processing_class=tok,
        data_collator=DataCollatorForTokenClassification(tok),
        compute_metrics=compute_metrics,
    )

    opt = trainer.create_optimizer()
    lrs = sorted({round(g["lr"], 6) for g in opt.param_groups})
    assert lrs == sorted([1e-3, 3e-3, 20e-3])

    trainer.train()
    eval_res = trainer.evaluate()
    assert "eval_f1" in eval_res and 0.0 <= eval_res["eval_f1"] <= 1.0

    # Save without contaminating HF model weights with crf.*
    save_dir = tmp_path / "saved"
    save_dir.mkdir()
    crf_mod = trainer.model._modules.pop("crf")
    try:
        trainer.save_model(str(save_dir))
    finally:
        trainer.model._modules["crf"] = crf_mod
    torch.save({"state_dict": {k: v.detach().cpu() for k, v in crf_mod.state_dict().items()}}, save_dir / "crf.pt")
    tok.save_pretrained(str(save_dir))
    (save_dir / "ner_meta.json").write_text(
        json.dumps({"head": "crf", "normalize_homoglyphs": True, "constrain_iob2": True, "max_length": 32}),
        encoding="utf-8",
    )

    # Plain HF reload works cleanly without unexpected keys
    hf_only = AutoModelForTokenClassification.from_pretrained(save_dir)
    assert not hasattr(hf_only, "crf")

    # Full load_ner_model restores CRF + metadata and runs predict
    reloaded, reloaded_tok = load_ner_model(save_dir, device="cpu")
    assert torch.allclose(reloaded.crf.transitions, crf_mod.transitions)
    preds = predict(reloaded, reloaded_tok, sents[:2])
    assert [len(p) for p in preds] == [3, 3]
