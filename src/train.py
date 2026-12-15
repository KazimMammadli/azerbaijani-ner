import argparse
import json
import sys
import tempfile
from pathlib import Path

import mlflow
import numpy as np
import torch
from datasets import Dataset
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
    set_seed,
)

from src.align import tokenize_and_align
from src.augment import augment_train_set, is_hard_empty
from src.azwikiner import AZWIKINER_DIR, clean_test
from src.config import (
    ENTITY_TYPES,
    EXPERIMENT,
    ID2LABEL,
    LABEL2ID,
    LABELS,
    MODELS,
    OWN_TEST,
    SEED,
    TRACKING_URI,
)
from src.crf import LinearChainCRF, pack_word_tensors
from src.data import load_wikiann, read_conll, write_conll
from src.evaluate import evaluate_on, log_eval
from src.freeze import check_frozen
from src.metrics import restrict, seqeval_report
from src.negatives import fp_rate, load_negative_sets, lowercase_filter, mix_negatives
from src.predict import predict
from src.text import az_lower, az_upper, normalize_tokens


def to_dataset(
    sents,
    tokenizer,
    max_length: int = 128,
    normalize_homoglyphs: bool = False,
) -> Dataset:
    tokens = [normalize_tokens(t) if normalize_homoglyphs else t for t, _ in sents]
    ds = Dataset.from_dict({
        "tokens": tokens,
        "ner_tags": [[LABEL2ID[l] for l in ls] for _, ls in sents],
    })
    return ds.map(
        lambda b: tokenize_and_align(b, tokenizer, max_length),
        batched=True,
        remove_columns=ds.column_names,
    )


class WeightedTrainer(Trainer):
    def __init__(self, *a, class_weights, **kw):
        super().__init__(*a, **kw)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        w = self.class_weights.to(outputs.logits.device)
        loss = torch.nn.CrossEntropyLoss(weight=w, ignore_index=-100)(
            outputs.logits.view(-1, len(LABELS)), labels.view(-1)
        )
        return (loss, outputs) if return_outputs else loss


class CRFTrainer(Trainer):
    """Trainer for word-level Linear-Chain CRF with differential LRs and Viterbi eval."""

    def create_optimizer(self, model=None) -> torch.optim.Optimizer:
        opt_model = self.model if model is None else model
        if self.optimizer is None:
            decay_parameters = set(self.get_decay_parameter_names(opt_model))
            base_lr = self.args.learning_rate

            crf_params, cls_decay, cls_nodecay, bb_decay, bb_nodecay = [], [], [], [], []
            for n, p in opt_model.named_parameters():
                if not p.requires_grad:
                    continue
                if n.startswith("crf.") or ".crf." in n:
                    crf_params.append(p)
                elif n.startswith("classifier.") or ".classifier." in n:
                    (cls_decay if n in decay_parameters else cls_nodecay).append(p)
                else:
                    (bb_decay if n in decay_parameters else bb_nodecay).append(p)

            groups = [
                {"params": crf_params, "lr": base_lr * 20.0, "weight_decay": 0.0},
                {"params": cls_decay, "lr": base_lr * 3.0, "weight_decay": self.args.weight_decay},
                {"params": cls_nodecay, "lr": base_lr * 3.0, "weight_decay": 0.0},
                {"params": bb_decay, "lr": base_lr, "weight_decay": self.args.weight_decay},
                {"params": bb_nodecay, "lr": base_lr, "weight_decay": 0.0},
            ]
            optimizer_grouped_parameters = [g for g in groups if g["params"]]
            optimizer_cls, optimizer_kwargs = self.get_optimizer_cls_and_kwargs(self.args, opt_model)
            self.optimizer = optimizer_cls(optimizer_grouped_parameters, **optimizer_kwargs)
        return self.optimizer

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        valid_mask = labels != -100
        w_em, w_mask, w_tags = pack_word_tensors(outputs.logits, valid_mask, labels)
        loss = model.crf(w_em, w_tags, w_mask)
        if not return_outputs:
            return loss
        if not model.training:
            paths = model.crf.decode(w_em, w_mask)
            viterbi_logits = torch.zeros_like(outputs.logits)
            for b, path in enumerate(paths):
                positions = valid_mask[b].nonzero(as_tuple=False).squeeze(1).tolist()
                for pos, tag_id in zip(positions, path):
                    viterbi_logits[b, pos, tag_id] = 10.0
            return loss, {"logits": viterbi_logits}
        return loss, outputs


def compute_metrics(eval_pred):
    preds, labels = eval_pred
    preds = preds.argmax(-1)
    g, p = [], []
    for pr, lb in zip(preds, labels):
        keep = lb != -100
        g.append([ID2LABEL[x] for x in lb[keep]])
        p.append([ID2LABEL[x] for x in pr[keep]])
    r = seqeval_report(g, p)["micro avg"]
    return {"f1": r["f1-score"], "precision": r["precision"], "recall": r["recall"]}


def _parse_test_files(items: list[str], ap: argparse.ArgumentParser) -> list[tuple[str, Path]]:
    out, seen = [], set()
    for item in items:
        if "=" not in item:
            ap.error(f"--test-files item must be name=path, got {item!r}")
        name, path = item.split("=", 1)
        if not name or not path:
            ap.error(f"--test-files item must have non-empty name and path, got {item!r}")
        if name in seen:
            ap.error(f"duplicate --test-files name: {name!r}")
        seen.add(name)
        out.append((name, Path(path)))
    return out


def parse_args(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=MODELS, required=True)
    ap.add_argument("--loss", choices=["plain", "weighted"], default="plain")
    ap.add_argument("--head", choices=["softmax", "crf"], default="softmax")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=128)
    ap.add_argument("--grad-accum", type=int, default=1)
    ap.add_argument("--lr-scheduler", choices=["linear", "cosine"], default="linear")
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--normalize-homoglyphs", action="store_true")
    ap.add_argument("--org-oversample", type=int, default=1)
    ap.add_argument("--hard-empty-oversample", type=int, default=1)
    ap.add_argument("--case-aug-lower", type=float, default=0.0)
    ap.add_argument("--case-aug-upper", type=float, default=0.0)
    ap.add_argument("--quote-aug", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--run-name", default=None)
    ap.add_argument("--tracking-uri", default=TRACKING_URI)
    ap.add_argument("--skip-own-test", action="store_true")
    ap.add_argument("--neg-dir", type=Path, default=None)
    ap.add_argument("--neg-ratio", type=float, default=0.0)
    ap.add_argument("--save-model", type=Path, default=None)
    ap.add_argument("--azwikiner-dir", type=Path, default=AZWIKINER_DIR)
    ap.add_argument("--train-file", type=Path, default=None)
    ap.add_argument("--val-file", type=Path, default=None)
    ap.add_argument("--test-files", nargs="+", default=None, metavar="NAME=PATH")
    ap.add_argument("--gen-val-file", type=Path, default=None)
    ap.add_argument("--gen-test-file", type=Path, default=None)
    a = ap.parse_args(argv)

    if a.head == "crf" and a.loss == "weighted":
        ap.error("--head crf cannot be combined with --loss weighted")
    if a.batch_size <= 0:
        ap.error("--batch-size must be > 0")
    if a.max_length <= 0:
        ap.error("--max-length must be > 0")
    if a.grad_accum <= 0:
        ap.error("--grad-accum must be > 0")
    if a.weight_decay < 0.0:
        ap.error("--weight-decay must be >= 0")
    if a.org_oversample < 1 or a.hard_empty_oversample < 1:
        ap.error("--org-oversample and --hard-empty-oversample must be >= 1")
    for flag, val in (
        ("--case-aug-lower", a.case_aug_lower),
        ("--case-aug-upper", a.case_aug_upper),
        ("--quote-aug", a.quote_aug),
    ):
        if not 0.0 <= val <= 1.0:
            ap.error(f"{flag} must be in [0.0, 1.0]")
    if not 0 <= a.neg_ratio < 1:
        ap.error("--neg-ratio must be in [0, 1)")
    if a.neg_ratio > 0 and a.neg_dir is None:
        ap.error("--neg-ratio > 0 requires --neg-dir")
    if (a.train_file is None) != (a.val_file is None):
        ap.error("--train-file and --val-file must be set together")
    if a.test_files is not None:
        if a.train_file is None:
            ap.error("--test-files requires --train-file and --val-file")
        a.test_files = _parse_test_files(a.test_files, ap)
    return a


def load_splits(a):
    if a.train_file is not None:
        train_full = read_conll(a.train_file)
        val = read_conll(a.val_file)
        sets = [(name, read_conll(path)) for name, path in (a.test_files or [])]
        if not a.skip_own_test:
            sets.append(("own_test", read_conll(OWN_TEST)))
        neg_check_test = [s for _, sents in sets for s in sents]
        return train_full, val, neg_check_test, sets
    train_full, val, test = (load_wikiann(s) for s in ("train", "validation", "test"))
    sets = [("wikiann_test", test)]
    if a.azwikiner_dir.exists():
        sets.append(("azwikiner_test", clean_test(train_full + val, a.azwikiner_dir)))
    if not a.skip_own_test:
        sets.append(("own_test", read_conll(OWN_TEST)))
    return train_full, val, test, sets


def _save_trained_model(save_dir: Path, trainer: Trainer, tok, a) -> None:
    save_dir.mkdir(parents=True, exist_ok=True)
    if a.head == "crf":
        crf_mod = trainer.model._modules.pop("crf")
        try:
            trainer.save_model(str(save_dir))
        finally:
            trainer.model._modules["crf"] = crf_mod
        torch.save(
            {"state_dict": {k: v.detach().cpu() for k, v in crf_mod.state_dict().items()}},
            save_dir / "crf.pt",
        )
    else:
        trainer.save_model(str(save_dir))
    tok.save_pretrained(str(save_dir))
    (save_dir / "ner_meta.json").write_text(
        json.dumps(
            {
                "head": a.head,
                "normalize_homoglyphs": a.normalize_homoglyphs,
                "constrain_iob2": a.head == "crf",
                "max_length": a.max_length,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    mlflow.log_param("save_model", str(save_dir))


def _eval_gen_jsonl(prefix: str, jsonl_path: Path, model, tok, tmp_dir: str) -> None:
    rows = [
        json.loads(line)
        for line in jsonl_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    sents = [(r["tokens"], r["tags"]) for r in rows]
    domains = [r["domain"] for r in rows]
    preds = predict(model, tok, sents)
    gold_restricted = [restrict(labs, ENTITY_TYPES) for _, labs in sents]

    rep = seqeval_report(gold_restricted, preds)
    metrics = {f"{prefix}_f1": rep["micro avg"]["f1-score"]}
    for typ in ENTITY_TYPES:
        metrics[f"{prefix}_{typ}_f1"] = rep.get(typ, {}).get("f1-score", 0.0)

    for dom, key in (
        ("news_official", f"{prefix}_news_f1"),
        ("informal_lowercase", f"{prefix}_lc_f1"),
        ("allcaps_official", f"{prefix}_allcaps_f1"),
    ):
        idxs = [i for i, d in enumerate(domains) if d == dom]
        if idxs:
            dom_rep = seqeval_report([gold_restricted[i] for i in idxs], [preds[i] for i in idxs])
            metrics[key] = dom_rep["micro avg"]["f1-score"]

    hn_idxs = [i for i, d in enumerate(domains) if d == "hard_negatives"]
    if hn_idxs:
        metrics[f"{prefix}_hard_neg_fp"] = fp_rate([preds[i] for i in hn_idxs])

    mlflow.log_metrics(metrics)
    p = Path(tmp_dir) / f"pred_{prefix}.conll"
    write_conll(p, [(t, l) for (t, _), l in zip(sents, preds)])
    mlflow.log_artifact(str(p))


def main(argv=None):
    a = parse_args(argv)
    run_name = a.run_name or f"{a.model}-{a.loss}-s{a.seed}"

    if not a.skip_own_test:
        check_frozen(OWN_TEST)  # fail before any compute
    set_seed(a.seed)
    train_full, val, neg_check_test, sets = load_splits(a)
    train_orig = list(train_full[:a.max_train])
    train = list(train_orig)
    neg, neg_sha = {}, {}
    if a.neg_dir is not None:
        neg, neg_sha = load_negative_sets(a.neg_dir, neg_check_test)
        train = mix_negatives(train, neg["pool"], a.neg_ratio, a.seed)
    if (
        a.org_oversample > 1
        or a.hard_empty_oversample > 1
        or a.case_aug_lower > 0.0
        or a.case_aug_upper > 0.0
        or a.quote_aug > 0.0
    ):
        train = augment_train_set(
            train,
            seed=a.seed,
            org_oversample=a.org_oversample,
            hard_empty_oversample=a.hard_empty_oversample,
            lower_prob=a.case_aug_lower,
            upper_prob=a.case_aug_upper,
            quote_prob=a.quote_aug,
        )

    tok = AutoTokenizer.from_pretrained(MODELS[a.model])
    model = AutoModelForTokenClassification.from_pretrained(
        MODELS[a.model], num_labels=len(LABELS), id2label=ID2LABEL, label2id=LABEL2ID
    )
    if a.head == "crf":
        model.crf = LinearChainCRF(LABELS)

    args = TrainingArguments(
        output_dir=f"checkpoints/{run_name}",
        num_train_epochs=a.epochs,
        learning_rate=a.lr,
        seed=a.seed,
        per_device_train_batch_size=a.batch_size,
        per_device_eval_batch_size=32,
        gradient_accumulation_steps=a.grad_accum,
        lr_scheduler_type=a.lr_scheduler,
        weight_decay=a.weight_decay,
        fp16=torch.cuda.is_available(),
        optim="adamw_torch_fused",
        warmup_steps=0.1,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="f1",
        report_to="none",
        logging_steps=50,
    )
    kw = dict(
        model=model,
        args=args,
        train_dataset=to_dataset(train, tok, a.max_length, a.normalize_homoglyphs),
        eval_dataset=to_dataset(val, tok, a.max_length, a.normalize_homoglyphs),
        processing_class=tok,
        data_collator=DataCollatorForTokenClassification(tok),
        compute_metrics=compute_metrics,
    )
    if a.head == "crf":
        trainer = CRFTrainer(**kw)
    elif a.loss == "weighted":
        freq = np.bincount([LABEL2ID[l] for _, ls in train for l in ls], minlength=len(LABELS)).clip(min=1)
        w = 1 / np.sqrt(freq)
        kw["class_weights"] = torch.tensor(w / w.mean(), dtype=torch.float32)
        trainer = WeightedTrainer(**kw)
    else:
        trainer = Trainer(**kw)

    mlflow.set_tracking_uri(a.tracking_uri)
    mlflow.set_experiment(EXPERIMENT)
    with mlflow.start_run(run_name=run_name), tempfile.TemporaryDirectory() as tmp:
        params = {
            "model": a.model,
            "loss": a.loss,
            "head": a.head,
            "lr": a.lr,
            "batch_size": a.batch_size,
            "epochs": a.epochs,
            "max_length": a.max_length,
            "grad_accum": a.grad_accum,
            "lr_scheduler": a.lr_scheduler,
            "weight_decay": a.weight_decay,
            "normalize_homoglyphs": a.normalize_homoglyphs,
            "org_oversample": a.org_oversample,
            "hard_empty_oversample": a.hard_empty_oversample,
            "case_aug_lower": a.case_aug_lower,
            "case_aug_upper": a.case_aug_upper,
            "quote_aug": a.quote_aug,
            "seed": a.seed,
            "max_train": a.max_train,
            "neg_ratio": a.neg_ratio,
            "n_train_orig": len(train_orig),
            "n_train": len(train),
        }
        if a.train_file is not None:
            params.update({
                "train_file": str(a.train_file),
                "val_file": str(a.val_file),
                "test_files": ",".join(f"{n}={p}" for n, p in (a.test_files or [])),
            })
        mlflow.log_params(params)
        mlflow.log_params({f"neg_sha256_{k}": v for k, v in neg_sha.items()})
        trainer.train()
        mlflow.log_metric("val_f1", trainer.evaluate()["eval_f1"])

        trainer.model.ner_normalize_homoglyphs = a.normalize_homoglyphs
        trainer.model.ner_constrain_iob2 = a.head == "crf"

        if a.save_model is not None:
            _save_trained_model(a.save_model, trainer, tok, a)

        val_gold_restricted = [restrict(l, ENTITY_TYPES) for _, l in val]
        val_lowercased = [([az_lower(t) for t in toks], labs) for toks, labs in val]
        val_uppercased = [([az_upper(t) for t in toks], labs) for toks, labs in val]
        val_extra = {
            "val_lc_f1": seqeval_report(val_gold_restricted, predict(trainer.model, tok, val_lowercased))["micro avg"]["f1-score"],
            "val_up_f1": seqeval_report(val_gold_restricted, predict(trainer.model, tok, val_uppercased))["micro avg"]["f1-score"],
        }
        hard_empty_val = [s for s in val if is_hard_empty(s)]
        if hard_empty_val:
            val_extra["val_hard_empty_fp"] = fp_rate(predict(trainer.model, tok, hard_empty_val))
        mlflow.log_metrics(val_extra)

        torch.cuda.empty_cache()
        for name, gold in sets:
            pred = predict(trainer.model, tok, gold)
            log_eval(name, evaluate_on(gold, pred, train_orig, ENTITY_TYPES))
            p = Path(tmp) / f"pred_{name}.conll"
            write_conll(p, [(t, l) for (t, _), l in zip(gold, pred)])
            mlflow.log_artifact(str(p))

        for key, split in (("neg_val", "validation"), ("neg_test", "test")):
            if split not in neg:
                continue
            gold = neg[split]
            pred = predict(trainer.model, tok, gold)
            lc = [lowercase_filter(t, l) for (t, _), l in zip(gold, pred)]
            mlflow.log_metrics({f"{key}_fp": fp_rate(pred), f"{key}_fp_lc": fp_rate(lc)})
            p = Path(tmp) / f"pred_{key}.conll"
            write_conll(p, [(t, l) for (t, _), l in zip(gold, pred)])
            mlflow.log_artifact(str(p))

        if a.gen_val_file is not None:
            _eval_gen_jsonl("gen_val", a.gen_val_file, trainer.model, tok, tmp)
        if a.gen_test_file is not None:
            _eval_gen_jsonl("gen_test", a.gen_test_file, trainer.model, tok, tmp)


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as e:
        sys.exit(f"error: {e}")
