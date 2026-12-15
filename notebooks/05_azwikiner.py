# %% azWikiNER (gold) vs WikiANN az (silver). Run: PYTHONPATH=. python notebooks/05_azwikiner.py
import json
import random
from collections import defaultdict

from src.agreement import span_f1
from src.audit import _key, exact_overlap, extract_spans, label_stats, template_overlap
from src.azwikiner import clean_test, load_azwikiner
from src.baseline import DictTagger
from src.config import ENTITY_TYPES, SEED
from src.data import load_wikiann, read_conll
from src.metrics import bootstrap_ci, error_breakdown, seqeval_report

PRED = "mlruns/1/3e701bbcb1f54b028d909f0dd423c501/artifacts/pred_wikiann_test.conll"
AZ_SPLITS, WA_SPLITS = ("train", "dev", "test"), ("train", "validation", "test")
az = {s: load_azwikiner(s) for s in AZ_SPLITS}
az_raw = {s: load_azwikiner(s, mapped=False) for s in AZ_SPLITS}
wa = {s: load_wikiann(s) for s in WA_SPLITS}
out = {"az_stats": {s: label_stats(d) for s, d in az.items()}}

# %% a. overlap matrix (exact az_lower token match)
out["overlap_matrix"] = {a: {w: len(exact_overlap(az[a], wa[w])) for w in WA_SPLITS} for a in AZ_SPLITS}
az_all = [s for a in AZ_SPLITS for s in az[a]]
az_all_raw = [s for a in AZ_SPLITS for s in az_raw[a]]
matched_wa = exact_overlap(wa["test"], az_all)
by_key = defaultdict(list)
for i, (t, _) in enumerate(az_all):
    by_key[_key(t)].append(i)
pairs = [(i, by_key[_key(wa["test"][i][0])]) for i in matched_wa]
same_tok = sum(az_all_raw[js[0]][0] == wa["test"][i][0] for i, js in pairs)
out["test_match"] = {"wikiann_test": len(wa["test"]), "matched": len(pairs), "identical_tokens": same_tok,
                     "wikiann_train_in_az": len(exact_overlap(wa["train"], az_all)),
                     "wikiann_validation_in_az": len(exact_overlap(wa["validation"], az_all))}

# %% b. silver vs gold on matched WikiANN test sentences
idx = [i for i, _ in pairs]
silver = [wa["test"][i] for i in idx]
gold = [az_all[js[0]] for _, js in pairs]
multi = [(i, js) for i, js in pairs if len(js) > 1]
multi_diff = [i for i, js in multi if len({tuple(az_all[j][1]) for j in js}) > 1]
g_labs, s_labs = [l for _, l in gold], [l for _, l in silver]
rep = seqeval_report(g_labs, s_labs, ENTITY_TYPES)
rng = random.Random(SEED)
diff = [k for k in range(len(idx)) if g_labs[k] != s_labs[k]]

out["silver_vs_gold"] = {
    "n": len(idx), "multi_match": len(multi), "multi_match_diff_labels": len(multi_diff),
    "n_sentences_differ": len(diff),
    "span_f1": span_f1(gold, silver),
    "per_type": {t: {k: float(rep[t][k]) for k in ("precision", "recall", "f1-score", "support")} for t in sorted(ENTITY_TYPES)},
    "micro": {k: float(rep["micro avg"][k]) for k in ("precision", "recall", "f1-score")},
    "breakdown_gold_vs_silver": error_breakdown(g_labs, s_labs),
    "examples": [{"wikiann_idx": idx[k], "tokens": gold[k][0], "gold": g_labs[k], "silver": s_labs[k]} for k in sorted(rng.sample(diff, min(10, len(diff))))],
}

# %% c. re-score existing predictions on the matched sentences
xlmr_all = read_conll(PRED)
assert [t for t, _ in xlmr_all] == [t for t, _ in wa["test"]], "prediction tokens differ from WikiANN test"
tagger = DictTagger()
tagger.fit(wa["train"])
preds = {"xlmr_dev_s42": [xlmr_all[i][1] for i in idx], "dict_wikiann_train": [tagger.predict(t) for t, _ in silver]}


def spanset(labs):
    return set(extract_spans(labs))


def rescore(pred):
    sv, gd = bootstrap_ci(s_labs, pred), bootstrap_ci(g_labs, pred)
    r = {"vs_silver": dict(zip(("f1", "ci_low", "ci_high"), sv)), "vs_gold": dict(zip(("f1", "ci_low", "ci_high"), gd)),
         "pred_spans": 0, "agree_gold_not_silver": 0, "agree_silver_not_gold": 0, "agree_both": 0, "agree_neither": 0}
    for p, s, g in zip(pred, s_labs, g_labs):
        ps, ss, gs = spanset(p), spanset(s), spanset(g)
        r["pred_spans"] += len(ps)
        r["agree_gold_not_silver"] += len(ps & gs - ss)
        r["agree_silver_not_gold"] += len(ps & ss - gs)
        r["agree_both"] += len(ps & ss & gs)
        r["agree_neither"] += len(ps - ss - gs)
    return r


out["rescore"] = {name: rescore(p) for name, p in preds.items()}
out["rescore"]["silver_as_pred_vs_gold"] = dict(zip(("f1", "ci_low", "ci_high"), bootstrap_ci(g_labs, s_labs)))

# %% d. clean test
ref = wa["train"] + wa["validation"]
test = az["test"]
ex, tm = set(exact_overlap(test, ref)), set(template_overlap(test, ref))
clean = clean_test(ref)
out["clean_test"] = {"az_test": len(test), "removed_exact": len(ex), "removed_template_only": len(tm - ex),
                     "removed_total": len(ex | tm), "kept": len(clean), "stats": label_stats(clean),
                     "in_wikiann_test": len(exact_overlap(clean, wa["test"]))}
print(json.dumps(out, indent=1, ensure_ascii=False))
