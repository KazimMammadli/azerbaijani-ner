from src.config import LABELS, LABEL2ID, ID2LABEL, SEED, TRACKING_URI


def test_label_maps_consistent():
    assert LABELS[0] == "O" and len(LABELS) == 7
    assert all(ID2LABEL[LABEL2ID[l]] == l for l in LABELS)
    assert SEED == 42 and TRACKING_URI.startswith("sqlite:///")
