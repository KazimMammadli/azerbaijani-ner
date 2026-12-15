import pytest

from src import azwikiner
from src.azwikiner import AZWIKINER_DIR, clean_test, load_azwikiner, map_labels


def test_map_labels_drops_and_merges_types():
    labs = ["B-GPE", "I-GPE", "O", "B-TITLE", "B-PER", "I-PER", "B-NORP", "B-FAC"]
    assert map_labels(labs) == ["B-LOC", "I-LOC", "O", "O", "B-PER", "I-PER", "O", "B-LOC"]


def test_map_labels_keeps_adjacent_spans_separate():
    assert map_labels(["B-LOC", "B-GPE"]) == ["B-LOC", "B-LOC"]
    assert map_labels(["B-LOC", "I-LOC", "B-GPE", "I-GPE"]) == ["B-LOC", "I-LOC", "B-LOC", "I-LOC"]


def test_map_labels_ignores_stray_other():
    assert map_labels(["OTHER", "B-PER"]) == ["O", "B-PER"]


def test_clean_test_drops_exact_and_template_overlap(monkeypatch):
    test = [
        (["Bakı", "rayonu"], ["B-GPE", "O"]),         # exact overlap
        (["Gəncə", "rayonu"], ["B-GPE", "O"]),        # template overlap
        (["Quba", "şəhəri"], ["B-GPE", "O"]),         # kept
        (["Nəsimi", "rayonu"], ["B-NORP", "O"]),      # NORP -> O, so template differs: kept
    ]
    monkeypatch.setattr(azwikiner, "load_azwikiner", lambda split, mapped=True: azwikiner.map_sents(test))
    exclude = [(["Bakı", "rayonu"], ["B-LOC", "O"])]
    out = clean_test(exclude)
    assert [t for t, _ in out] == [["Quba", "şəhəri"], ["Nəsimi", "rayonu"]]
    assert out[0][1] == ["B-LOC", "O"]


@pytest.mark.skipif(not AZWIKINER_DIR.exists(), reason="azWikiNER data not downloaded (gitignored)")
def test_loader_sizes_and_labels():
    sizes = {s: len(load_azwikiner(s)) for s in ("train", "dev", "test")}
    assert sizes == {"train": 13483, "dev": 1639, "test": 1618}
    labels = {l for _, ls in load_azwikiner("test") for l in ls}
    assert labels <= {"O", "B-PER", "I-PER", "B-ORG", "I-ORG", "B-LOC", "I-LOC"}
    raw = {l[2:] for _, ls in load_azwikiner("test", mapped=False) for l in ls if l != "O"}
    assert "GPE" in raw


def test_directory_argument(tmp_path):
    (tmp_path / "test.txt").write_text("Bakı\tB-GPE\nrayonu\tO\n\nQuba\tB-GPE\n", encoding="utf-8")
    assert load_azwikiner("test", directory=tmp_path)[0] == (["Bakı", "rayonu"], ["B-LOC", "O"])
    out = clean_test([(["Bakı", "rayonu"], ["B-LOC", "O"])], directory=tmp_path)
    assert out == [(["Quba"], ["B-LOC"])]
