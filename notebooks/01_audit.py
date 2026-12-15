# %% WikiANN az audit (percent-format notebook; run: python notebooks/01_audit.py)
import json
from src.data import load_wikiann
from src.audit import label_stats, exact_overlap, template_overlap, near_dup, entity_overlap

tr, va, te = (load_wikiann(s) for s in ("train", "validation", "test"))
out = {"stats": {n: label_stats(d) for n, d in [("train", tr), ("validation", va), ("test", te)]}}
for name, d in [("validation", va), ("test", te)]:
    out[f"{name}_vs_train"] = {
        "exact": len(exact_overlap(d, tr)),
        "template": len(template_overlap(d, tr)),
        "near_dup_0.9": len({i for i, _, _ in near_dup(d, tr, 0.9)}),
        "entities": entity_overlap(tr, d),
        "n": len(d),
    }
out["train_internal_dups"] = len(tr) - len({tuple(t) for t, _ in tr})
print(json.dumps(out, indent=1, ensure_ascii=False))
