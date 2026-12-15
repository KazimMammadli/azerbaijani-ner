import json
from pathlib import Path

import pytest

from src.audit import _template, exact_overlap, near_dup, template_overlap
from src.data import read_conll
from src.negatives import sha256_file
from src.resplit import (build_unified_corpus, cluster_corpus, stratified_group_split,
                         verify_split, write_resplit)


def _sent(toks, labs):
    return (list(toks), list(labs))


def test_build_unified_corpus_matches_silver_and_keeps_unmatched():
    az = {
        "train": [
            _sent(["Bakı", "şəhəri"], ["B-LOC", "O"]),
            _sent(["Yalnız", "gold"], ["O", "O"]),
        ],
        "dev": [_sent(["İSTANBUL", "limanı"], ["B-LOC", "O"])],
        "test": [_sent(["Əli", "gəldi"], ["B-PER", "O"])],
    }
    wa = {
        "train": [
            _sent(["Bakı", "şəhəri"], ["B-ORG", "O"]),
            _sent(["Bakı", "şəhəri"], ["B-ORG", "O"]),  # duplicate in WikiANN, same labels
        ],
        "validation": [_sent(["istanbul", "limanı"], ["B-LOC", "O"])],  # case-only diff via az_lower
        "test": [],
    }
    records, stats = build_unified_corpus(az, wa)
    assert len(records) == 4
    assert stats["n_az_total"] == 4
    assert stats["n_matched"] == 2 and stats["n_unmatched"] == 2
    assert stats["n_identical_tokens"] == 1 and stats["n_case_only_diff"] == 1
    assert stats["n_multi_wa_match"] == 1 and stats["n_multi_wa_diff_labels"] == 0
    assert records[0]["matched"] and records[0]["silver"] == ["B-ORG", "O"] and records[0]["gold"] == ["B-LOC", "O"]
    assert not records[1]["matched"] and records[1]["silver"] is None
    assert records[2]["matched"] and records[2]["tokens"] == ["İSTANBUL", "limanı"] and records[2]["silver"] == ["B-LOC", "O"]


def test_cluster_corpus_links_exact_template_and_near_dup_with_cap():
    # 0 & 1: exact dup (different case)
    # 2 & 3: same non-capped template (<LOC> şəhəri)
    # 4 & 5: near-dup >= 0.8 (9/10 shared tokens)
    # 6, 7, 8: trivial template (<PER>) with freq=3 > cap=2 -> must NOT be linked by template
    # 9: singleton
    az_sents = [
        _sent(["Bakı", "mərkəzdir"], ["B-LOC", "O"]),
        _sent(["bakı", "mərkəzdir"], ["B-LOC", "O"]),
        _sent(["Gəncə", "şəhəri"], ["B-LOC", "O"]),
        _sent(["Sumqayıt", "şəhəri"], ["B-LOC", "O"]),
        _sent(["a", "b", "c", "d", "e", "f", "g", "h", "i", "j"], ["O"] * 10),
        _sent(["a", "b", "c", "d", "e", "f", "g", "h", "i", "z"], ["O"] * 10),
        _sent(["Əli"], ["B-PER"]),
        _sent(["Vəli"], ["B-PER"]),
        _sent(["Həsən"], ["B-PER"]),
        _sent(["Unikal", "cümlə", "burada", "."], ["O", "O", "O", "O"]),
    ]
    records, _ = build_unified_corpus({"train": az_sents, "dev": [], "test": []},
                                      {"train": [], "validation": [], "test": []})
    groups, cstats = cluster_corpus(records, template_cap=2, near_dup_threshold=0.8)
    gid = {i: g for g, idxs in enumerate(groups) for i in idxs}
    assert gid[0] == gid[1]  # exact dup
    assert gid[2] == gid[3]  # non-capped template
    assert gid[4] == gid[5]  # near-dup
    assert len({gid[6], gid[7], gid[8]}) == 3  # capped trivial template not merged
    assert cstats["n_capped_templates"] == 1
    assert cstats["capped_templates"][0]["template"] == ["<PER>"]
    assert cstats["capped_templates"][0]["count"] == 3


def test_stratified_group_split_and_verify_no_leakage(tmp_path):
    # Build 60 diverse sentences across 50 groups (some multi-sentence, some capped templates, some matched)
    sents = []
    wa_train = []
    # 10 PER pairs sharing non-capped templates (size 2 each)
    for k in range(10):
        s1 = _sent([f"PersonA{k}", f"verb{k}", "etdi"], ["B-PER", "O", "O"])
        s2 = _sent([f"PersonB{k}", f"verb{k}", "etdi"], ["B-PER", "O", "O"])
        sents.extend([s1, s2])
        wa_train.append(_sent(s1[0], ["B-ORG", "O", "O"]))  # matched with different silver label
    # 10 ORG singletons
    for k in range(10):
        s = _sent([f"Org{k}", f"qurumu{k}", "yarandı"], ["B-ORG", "O", "O"])
        sents.append(s)
        wa_train.append(s)
    # 15 LOC singletons
    for k in range(15):
        s = _sent([f"City{k}", f"ərazisi{k}", "böyükdür"], ["B-LOC", "O", "O"])
        sents.append(s)
        if k % 2 == 0:
            wa_train.append(s)
    # 10 entity-free singletons
    for k in range(10):
        sents.append(_sent([f"word{k}", f"other{k}", f"tail{k}"], ["O", "O", "O"]))
    # 5 sentences of a trivial capped template (<LOC>,) with cap=3
    for k in range(5):
        sents.append(_sent([f"SoloLoc{k}"], ["B-LOC"]))

    records, _ = build_unified_corpus({"train": sents, "dev": [], "test": []},
                                      {"train": wa_train, "validation": [], "test": []})
    groups, cstats = cluster_corpus(records, template_cap=3, near_dup_threshold=0.8)
    split_groups = stratified_group_split(records, groups, seed=42)

    # Deterministic given seed
    assert split_groups == stratified_group_split(records, groups, seed=42)

    capped = {tuple(x["template"]) for x in cstats["capped_templates"]}
    report = verify_split(records, split_groups, groups, capped)
    assert report["group_leakage"] == 0
    assert all(v == 0 for v in report["exact_overlap"].values())
    assert all(v == 0 for v in report["uncapped_template_overlap"].values())

    # Write files and verify manifest + gold-only test + identical tokens for silver/gold matched
    manifest = write_resplit(tmp_path, records, groups, split_groups, {"seed": 42, "template_cap": 3})
    assert (tmp_path / "MANIFEST.json").exists()
    assert not (tmp_path / "test_silver.conll").exists()
    assert not (tmp_path / "val_silver.conll").exists()
    for rel, sha in manifest["files"].items():
        assert sha256_file(tmp_path / rel) == sha

    tr_g = read_conll(tmp_path / "train_gold.conll")
    tr_mg = read_conll(tmp_path / "train_matched_gold.conll")
    tr_ms = read_conll(tmp_path / "train_matched_silver.conll")
    va_g = read_conll(tmp_path / "val_gold.conll")
    te_g = read_conll(tmp_path / "test_gold.conll")

    assert len(tr_g) + len(va_g) + len(te_g) == len(sents)
    assert [t for t, _ in tr_mg] == [t for t, _ in tr_ms]
    assert len(tr_mg) < len(tr_g)
    # Zero cross-split exact overlap & zero cross-split near_dup
    assert exact_overlap(te_g, tr_g) == [] and exact_overlap(va_g, tr_g) == [] and exact_overlap(te_g, va_g) == []
    assert near_dup(te_g, tr_g, threshold=0.8) == []
    # Any cross-split template overlap must belong strictly to capped templates
    for i in template_overlap(te_g, tr_g):
        assert _template(*te_g[i]) in capped
    # Group IDs align 1-to-1 with written sentences and never cross splits
    gmap = json.loads((tmp_path / "groups.json").read_text())
    assert len(gmap["train_gold"]) == len(tr_g)
    assert len(gmap["train_matched"]) == len(tr_mg)
    assert len(gmap["val_gold"]) == len(va_g)
    assert len(gmap["test_gold"]) == len(te_g)
    assert set(gmap["train_gold"]).isdisjoint(gmap["val_gold"])
    assert set(gmap["train_gold"]).isdisjoint(gmap["test_gold"])
    assert set(gmap["val_gold"]).isdisjoint(gmap["test_gold"])


RESPLIT_DIR = Path("data/resplit")
CAPPED_9 = {
    ("<ORG>",),
    ("<PER>",),
    ("<LOC>",),
    ("'", "''", "<LOC>", "''", "'"),
    ("'", "''", "<PER>", "''", "'"),
    ("<LOC>", "(", "<LOC>", ")"),
    ("<LOC>", "(", "<LOC>", ")", "—", "<LOC>", "<LOC>", "kənd", "."),
    ("şəhristanın", "inzibati", "mərkəzi", "<LOC>", "şəhəridir", "."),
    ("'", "''", "<LOC>", "''", "'", "—", "<LOC>", "yerləşən", "şəhər", "<LOC>", "daxildir"),
}


@pytest.mark.skipif(not (RESPLIT_DIR / "train_gold.conll").exists(), reason="data/resplit/*.conll not generated")
def test_generated_resplit_files_pass_leak_checks():
    manifest = json.loads((RESPLIT_DIR / "MANIFEST.json").read_text(encoding="utf-8"))
    for rel, sha in manifest["files"].items():
        assert sha256_file(RESPLIT_DIR / rel) == sha
    assert not (RESPLIT_DIR / "test_silver.conll").exists()
    assert not (RESPLIT_DIR / "val_silver.conll").exists()

    tr = read_conll(RESPLIT_DIR / "train_gold.conll")
    tr_mg = read_conll(RESPLIT_DIR / "train_matched_gold.conll")
    tr_ms = read_conll(RESPLIT_DIR / "train_matched_silver.conll")
    va = read_conll(RESPLIT_DIR / "val_gold.conll")
    te = read_conll(RESPLIT_DIR / "test_gold.conll")

    assert len(tr) + len(va) + len(te) == 16740
    assert len(tr_mg) == len(tr_ms) and [t for t, _ in tr_mg] == [t for t, _ in tr_ms]

    gmap = json.loads((RESPLIT_DIR / "groups.json").read_text(encoding="utf-8"))
    assert len(gmap["train_gold"]) == len(tr)
    assert len(gmap["train_matched"]) == len(tr_mg)
    assert len(gmap["val_gold"]) == len(va)
    assert len(gmap["test_gold"]) == len(te)
    assert set(gmap["train_gold"]).isdisjoint(gmap["val_gold"])
    assert set(gmap["train_gold"]).isdisjoint(gmap["test_gold"])
    assert set(gmap["val_gold"]).isdisjoint(gmap["test_gold"])

    for a, b in ((va, tr), (te, tr), (te, va)):
        assert exact_overlap(a, b) == []
        for i in template_overlap(a, b):
            assert _template(*a[i]) in CAPPED_9
