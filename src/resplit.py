"""Leak-free group re-split of azWikiNER with matched WikiANN silver labels.

Usage: python -m src.resplit [--out-dir data/resplit] [--template-cap 100] [--seed 42]
"""
import argparse
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from src.audit import (_key, _template, entity_overlap, exact_overlap, extract_spans,
                       label_stats, near_dup, template_overlap)
from src.azwikiner import AZWIKINER_DIR, load_azwikiner
from src.config import SEED
from src.data import Sentence, load_wikiann, write_conll
from src.negatives import sha256_file

AZ_SPLITS = ("train", "dev", "test")
WA_SPLITS = ("train", "validation", "test")
SPLIT_NAMES = ("train", "val", "test")
DEFAULT_TEMPLATE_CAP = 100
DEFAULT_NEAR_DUP_THRESHOLD = 0.8
DEFAULT_RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}


def build_unified_corpus(
    az_splits: dict[str, list[Sentence]],
    wa_splits: dict[str, list[Sentence]],
) -> tuple[list[dict], dict]:
    """Pool azWikiNER (gold, mapped) and attach WikiANN silver labels by normalised token sequence."""
    wa_by_key: dict[tuple[str, ...], list[tuple[str, Sentence]]] = defaultdict(list)
    for sp in WA_SPLITS:
        for sent in wa_splits.get(sp, ()):
            wa_by_key[_key(sent[0])].append((sp, sent))

    records: list[dict] = []
    az_by_key: dict[tuple[str, ...], list[tuple[int, list[str]]]] = defaultdict(list)
    n_az_by_split: dict[str, int] = {}
    n_matched_by_az: Counter = Counter()
    n_matched_by_wa: Counter = Counter()
    n_identical = n_case_diff = n_multi = n_multi_diff = 0

    for sp in AZ_SPLITS:
        sents = az_splits.get(sp, ())
        n_az_by_split[sp] = len(sents)
        for toks, gold in sents:
            idx = len(records)
            k = _key(toks)
            az_by_key[k].append((idx, gold))
            matches = wa_by_key.get(k)
            if matches:
                wa_sp, (wa_toks, wa_labs) = matches[0]
                if len(wa_labs) != len(toks):
                    raise ValueError(f"matched length mismatch at idx {idx}: {len(toks)} vs {len(wa_labs)}")
                n_matched_by_az[sp] += 1
                n_matched_by_wa[wa_sp] += 1
                if wa_toks == toks:
                    n_identical += 1
                else:
                    n_case_diff += 1
                if len(matches) > 1:
                    n_multi += 1
                    if len({tuple(m[1][1]) for m in matches}) > 1:
                        n_multi_diff += 1
                records.append({
                    "idx": idx, "az_split": sp, "tokens": list(toks), "gold": list(gold),
                    "silver": list(wa_labs), "wa_split": wa_sp, "matched": True,
                })
            else:
                records.append({
                    "idx": idx, "az_split": sp, "tokens": list(toks), "gold": list(gold),
                    "silver": None, "wa_split": None, "matched": False,
                })

    n_total = len(records)
    n_matched = sum(1 for r in records if r["matched"])
    dup_keys = [v for v in az_by_key.values() if len(v) > 1]
    stats = {
        "n_az_total": n_total,
        "n_az_by_split": n_az_by_split,
        "n_matched": n_matched,
        "n_unmatched": n_total - n_matched,
        "match_ratio": n_matched / n_total if n_total else 0.0,
        "n_matched_by_az_split": {sp: n_matched_by_az[sp] for sp in AZ_SPLITS},
        "n_matched_by_wa_split": {sp: n_matched_by_wa[sp] for sp in WA_SPLITS},
        "n_identical_tokens": n_identical,
        "n_case_only_diff": n_case_diff,
        "n_multi_wa_match": n_multi,
        "n_multi_wa_diff_labels": n_multi_diff,
        "n_az_exact_dup_keys": len(dup_keys),
        "n_az_exact_dup_extra": sum(len(v) - 1 for v in dup_keys),
        "n_az_exact_dup_diff_labels": sum(1 for v in dup_keys if len({tuple(g) for _, g in v}) > 1),
    }
    return records, stats


def _size_bucket(n: int) -> str:
    for hi, label in ((1, "1"), (2, "2"), (5, "3-5"), (10, "6-10"), (25, "11-25"), (50, "26-50"), (100, "51-100")):
        if n <= hi:
            return label
    return ">100"


def cluster_corpus(
    records: list[dict],
    template_cap: int = DEFAULT_TEMPLATE_CAP,
    near_dup_threshold: float = DEFAULT_NEAR_DUP_THRESHOLD,
) -> tuple[list[list[int]], dict]:
    """Group sentences by exact duplicate, non-capped template, and near-duplicate (union-find)."""
    n = len(records)
    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    # 1. Exact duplicates
    by_key: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for i, r in enumerate(records):
        by_key[_key(r["tokens"])].append(i)
    n_exact_links = 0
    for idxs in by_key.values():
        for i in idxs[1:]:
            union(idxs[0], i)
            n_exact_links += 1

    # 2. Near-duplicates (reuse src.audit.near_dup)
    sents = [(r["tokens"], r["gold"]) for r in records]
    nd_pairs = [(i, j) for i, j, _ in near_dup(sents, sents, threshold=near_dup_threshold) if i < j]
    for i, j in nd_pairs:
        union(i, j)

    # 3. Templates (capped at template_cap)
    by_tmpl: dict[tuple[str, ...], list[int]] = defaultdict(list)
    for i, r in enumerate(records):
        by_tmpl[_template(r["tokens"], r["gold"])].append(i)
    capped_templates = []
    n_tmpl_links = 0
    for tmpl, idxs in sorted(by_tmpl.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        if len(idxs) > template_cap:
            capped_templates.append({"template": list(tmpl), "count": len(idxs)})
        else:
            for i in idxs[1:]:
                union(idxs[0], i)
                n_tmpl_links += 1

    by_root: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        by_root[find(i)].append(i)
    groups = [sorted(v) for v in sorted(by_root.values(), key=lambda g: g[0])]

    buckets = Counter(_size_bucket(len(g)) for g in groups)
    bucket_order = ("1", "2", "3-5", "6-10", "11-25", "26-50", "51-100", ">100")
    largest = []
    for gid, g in sorted(enumerate(groups), key=lambda kv: (-len(kv[1]), kv[0]))[:15]:
        tc = Counter(_template(records[i]["tokens"], records[i]["gold"]) for i in g)
        top_tmpl, top_cnt = tc.most_common(1)[0]
        largest.append({
            "group_id": gid,
            "size": len(g),
            "n_matched": sum(1 for i in g if records[i]["matched"]),
            "top_template": list(top_tmpl),
            "top_template_count": top_cnt,
            "example": " ".join(records[g[0]]["tokens"]),
        })

    stats = {
        "n_sents": n,
        "n_groups": len(groups),
        "template_cap": template_cap,
        "near_dup_threshold": near_dup_threshold,
        "n_exact_links": n_exact_links,
        "n_near_dup_pairs": len(nd_pairs),
        "n_template_links": n_tmpl_links,
        "n_capped_templates": len(capped_templates),
        "n_capped_sents": sum(x["count"] for x in capped_templates),
        "capped_templates": capped_templates,
        "size_distribution": {b: buckets.get(b, 0) for b in bucket_order},
        "largest_groups": largest,
    }
    return groups, stats


def _group_features(records: list[dict], g: list[int]) -> list[int]:
    n_per = n_org = n_loc = n_no_ent = n_matched = 0
    for i in g:
        r = records[i]
        spans = extract_spans(r["gold"])
        if not spans:
            n_no_ent += 1
        for t, _, _ in spans:
            if t == "PER":
                n_per += 1
            elif t == "ORG":
                n_org += 1
            elif t == "LOC":
                n_loc += 1
        if r["matched"]:
            n_matched += 1
    return [len(g), n_per, n_org, n_loc, n_no_ent, n_matched]


def stratified_group_split(
    records: list[dict],
    groups: list[list[int]],
    ratios: dict[str, float] = DEFAULT_RATIOS,
    seed: int = SEED,
) -> dict[str, list[int]]:
    """Assign whole groups to train/val/test to match target ratios on sents, PER/ORG/LOC, entity-free, and matched."""
    if abs(sum(ratios.values()) - 1.0) > 1e-6:
        raise ValueError(f"ratios must sum to 1, got {ratios}")
    names = tuple(ratios)
    feats = [_group_features(records, g) for g in groups]
    n_feat = len(feats[0]) if feats else 0
    totals = [sum(f[j] for f in feats) for j in range(n_feat)]
    targets = {s: [ratios[s] * totals[j] for j in range(n_feat)] for s in names}
    cur = {s: [0.0] * n_feat for s in names}

    order = list(range(len(groups)))
    random.Random(seed).shuffle(order)
    order.sort(key=lambda gid: -len(groups[gid]))  # stable: keeps seeded random order among ties

    assigned: dict[str, list[int]] = {s: [] for s in names}
    for gid in order:
        v = feats[gid]
        best_s, best_delta = None, float("inf")
        for s in names:
            delta = 0.0
            for j in range(n_feat):
                if totals[j] > 0 and targets[s][j] > 0:
                    delta += (2.0 * (cur[s][j] - targets[s][j]) * v[j] + v[j] * v[j]) / (targets[s][j] * totals[j])
            if delta < best_delta:
                best_delta, best_s = delta, s
        assigned[best_s].append(gid)
        for j in range(n_feat):
            cur[best_s][j] += v[j]

    return {s: sorted(gids) for s, gids in assigned.items()}


def _split_records(records: list[dict], groups: list[list[int]], gids: list[int]) -> tuple[list[dict], list[int]]:
    pairs = sorted((i, gid) for gid in gids for i in groups[gid])
    return [records[i] for i, _ in pairs], [gid for _, gid in pairs]


def verify_split(
    records: list[dict],
    split_groups: dict[str, list[int]],
    groups: list[list[int]],
    capped_templates: set[tuple[str, ...]],
) -> dict:
    """Verify zero group leakage, zero exact overlap, and zero uncapped template overlap across splits."""
    all_gids = [gid for gids in split_groups.values() for gid in gids]
    group_leakage = len(all_gids) - len(set(all_gids))
    if set(all_gids) != set(range(len(groups))):
        raise ValueError("split_groups is not a valid partition of groups")

    by_split: dict[str, list[Sentence]] = {}
    split_stats: dict[str, dict] = {}
    for s in SPLIT_NAMES:
        recs, _ = _split_records(records, groups, split_groups[s])
        sents = [(r["tokens"], r["gold"]) for r in recs]
        by_split[s] = sents
        st = label_stats(sents)
        st["n_groups"] = len(split_groups[s])
        st["n_matched"] = sum(1 for r in recs if r["matched"])
        st["matched_ratio"] = st["n_matched"] / len(recs) if recs else 0.0
        split_stats[s] = st

    pairs = (("val", "train"), ("test", "train"), ("test", "val"))
    exact_ov: dict[str, int] = {}
    total_tmpl_ov: dict[str, int] = {}
    uncapped_tmpl_ov: dict[str, int] = {}
    capped_tmpl_breakdown: dict[str, dict[str, int]] = {}

    for a, b in pairs:
        k = f"{a}_in_{b}"
        exact_ov[k] = len(exact_overlap(by_split[a], by_split[b]))
        t_idx = template_overlap(by_split[a], by_split[b])
        total_tmpl_ov[k] = len(t_idx)
        uncapped = 0
        capped_cnt: Counter = Counter()
        for i in t_idx:
            t = _template(*by_split[a][i])
            if t in capped_templates:
                capped_cnt[" ".join(t)] += 1
            else:
                uncapped += 1
        uncapped_tmpl_ov[k] = uncapped
        capped_tmpl_breakdown[k] = dict(capped_cnt.most_common())

    ent_ov = {
        "val_in_train": entity_overlap(by_split["train"], by_split["val"]),
        "test_in_train": entity_overlap(by_split["train"], by_split["test"]),
    }

    return {
        "group_leakage": group_leakage,
        "exact_overlap": exact_ov,
        "total_template_overlap": total_tmpl_ov,
        "uncapped_template_overlap": uncapped_tmpl_ov,
        "capped_template_overlap_breakdown": capped_tmpl_breakdown,
        "entity_overlap": ent_ov,
        "split_stats": split_stats,
    }


def write_resplit(
    out_dir: Path,
    records: list[dict],
    groups: list[list[int]],
    split_groups: dict[str, list[int]],
    metadata: dict,
) -> dict:
    """Write CoNLL split files (test is gold-only), groups.json, and MANIFEST.json."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    tr_recs, tr_gids = _split_records(records, groups, split_groups["train"])
    va_recs, va_gids = _split_records(records, groups, split_groups["val"])
    te_recs, te_gids = _split_records(records, groups, split_groups["test"])

    tr_matched = [(r, g) for r, g in zip(tr_recs, tr_gids) if r["matched"]]

    conll_files = {
        "train_gold.conll": [(r["tokens"], r["gold"]) for r in tr_recs],
        "train_matched_gold.conll": [(r["tokens"], r["gold"]) for r, _ in tr_matched],
        "train_matched_silver.conll": [(r["tokens"], r["silver"]) for r, _ in tr_matched],
        "val_gold.conll": [(r["tokens"], r["gold"]) for r in va_recs],
        "test_gold.conll": [(r["tokens"], r["gold"]) for r in te_recs],
    }
    for name, sents in conll_files.items():
        write_conll(out / name, sents)

    group_map = {
        "train_gold": tr_gids,
        "train_matched": [g for _, g in tr_matched],
        "val_gold": va_gids,
        "test_gold": te_gids,
    }
    (out / "groups.json").write_text(json.dumps(group_map, indent=2) + "\n", encoding="utf-8")

    file_names = [*sorted(conll_files), "groups.json"]
    manifest = {
        **metadata,
        "files": {name: sha256_file(out / name) for name in file_names},
    }
    (out / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def run_resplit(
    azwikiner_dir: Path = AZWIKINER_DIR,
    out_dir: Path = Path("data/resplit"),
    template_cap: int = DEFAULT_TEMPLATE_CAP,
    near_dup_threshold: float = DEFAULT_NEAR_DUP_THRESHOLD,
    seed: int = SEED,
) -> dict:
    az = {s: load_azwikiner(s, mapped=True, directory=azwikiner_dir) for s in AZ_SPLITS}
    wa = {s: load_wikiann(s) for s in WA_SPLITS}
    records, match_stats = build_unified_corpus(az, wa)
    groups, cluster_stats = cluster_corpus(records, template_cap=template_cap, near_dup_threshold=near_dup_threshold)
    split_groups = stratified_group_split(records, groups, ratios=DEFAULT_RATIOS, seed=seed)
    capped = {tuple(x["template"]) for x in cluster_stats["capped_templates"]}
    verification = verify_split(records, split_groups, groups, capped)
    assert verification["group_leakage"] == 0, verification["group_leakage"]
    assert all(v == 0 for v in verification["exact_overlap"].values()), verification["exact_overlap"]
    assert all(v == 0 for v in verification["uncapped_template_overlap"].values()), verification["uncapped_template_overlap"]

    metadata = {
        "seed": seed,
        "template_cap": template_cap,
        "near_dup_threshold": near_dup_threshold,
        "ratios": DEFAULT_RATIOS,
    }
    manifest = write_resplit(out_dir, records, groups, split_groups, metadata)
    return {
        "match_stats": match_stats,
        "cluster_stats": cluster_stats,
        "verification": verification,
        "manifest": manifest,
    }


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--azwikiner-dir", type=Path, default=AZWIKINER_DIR)
    ap.add_argument("--out-dir", type=Path, default=Path("data/resplit"))
    ap.add_argument("--template-cap", type=int, default=DEFAULT_TEMPLATE_CAP)
    ap.add_argument("--near-dup-threshold", type=float, default=DEFAULT_NEAR_DUP_THRESHOLD)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--stats-out", type=Path, default=None)
    a = ap.parse_args(argv)
    summary = run_resplit(a.azwikiner_dir, a.out_dir, a.template_cap, a.near_dup_threshold, a.seed)
    if a.stats_out is not None:
        a.stats_out.parent.mkdir(parents=True, exist_ok=True)
        a.stats_out.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({
        "n_az_total": summary["match_stats"]["n_az_total"],
        "n_matched": summary["match_stats"]["n_matched"],
        "n_groups": summary["cluster_stats"]["n_groups"],
        "n_capped_templates": summary["cluster_stats"]["n_capped_templates"],
        "splits": {k: v["n_sents"] for k, v in summary["verification"]["split_stats"].items()},
        "exact_overlap": summary["verification"]["exact_overlap"],
        "uncapped_template_overlap": summary["verification"]["uncapped_template_overlap"],
    }, indent=2))


if __name__ == "__main__":
    main()
