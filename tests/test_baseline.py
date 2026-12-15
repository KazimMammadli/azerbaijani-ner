from src.baseline import DictTagger, date_tag


def test_longest_match_wins():
    t = DictTagger()
    t.fit([(["Bakı", "Dövlət", "Universiteti"], ["B-ORG", "I-ORG", "I-ORG"]), (["Bakı"], ["B-LOC"])])
    assert t.predict(["Bakı", "Dövlət", "Universiteti", "açıldı"]) == ["B-ORG", "I-ORG", "I-ORG", "O"]


def test_unseen_is_O():
    t = DictTagger()
    t.fit([(["Bakı"], ["B-LOC"])])
    assert t.predict(["Gəncə"]) == ["O"]


def test_majority_type():
    t = DictTagger()
    t.fit([(["X"], ["B-ORG"]), (["X"], ["B-ORG"]), (["X"], ["B-LOC"])])
    assert t.predict(["X"]) == ["B-ORG"]


def test_az_case_in_lookup():
    t = DictTagger()
    t.fit([(["İstanbul"], ["B-LOC"])])
    assert t.predict(["istanbul"]) == ["B-LOC"]


def test_date_tag():
    assert date_tag(["3", "dekabr", "2026", "tarixində"]) == ["B-DATE", "I-DATE", "I-DATE", "O"]
    assert date_tag(["12.03.2026"]) == ["B-DATE"]
    assert date_tag(["dünən"]) == ["O"]
